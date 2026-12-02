from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
import torchaudio

root = Path('/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs/wavs_16khz')
manifest_dir = Path('/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
metadata_path = manifest_dir / 'train_800_diarized_whisper.wrd'
out_dir = manifest_dir / 'target_speaker_wavs'
out_dir.mkdir(parents=True, exist_ok=True)

with open(metadata_path, 'r') as f:
    lines = f.read().strip().split('\n')

spk2dur = defaultdict(float)
spk2wavs = defaultdict(list)
for i, l in tqdm(list(enumerate(lines))):
    wav_name, start, end = l.strip().split('\t')[:3]
    role = l.strip().split('\t')[3].split(':')[0].strip()
    if role == 'Participant':
        id_date = Path(wav_name).parent.name
        spk = id_date.split('_')[0]
                       
        start = int(start)
        end = int(end)
        spk2dur[spk] += (end - start) / 16e3 / 3600
        spk2wavs[spk].append([wav_name, start, end])

top_spks = sorted(spk2dur, key=lambda x:spk2dur[x], reverse=True)[:5]
print(top_spks, flush=True)
for spk in top_spks:
    print(f'{spk}\t{spk2dur[spk]}hr')
    (out_dir / spk).mkdir(parents=True, exist_ok=True)

    total_dur = 0
    for wav_name, start, end in tqdm(spk2wavs[spk]):
        wav_path = root / wav_name
        x, sr = torchaudio.load(wav_path)
        x = x[:, start:end]

        out_wav_name = f'{wav_path.stem}_{start}_{end}.wav'
        out_path = out_dir / spk / out_wav_name
        print(out_path, flush=True)
        torchaudio.save(str(out_path), x, sr)

        total_dur += (end - start) / 16e3
        if total_dur > 360:
            break

