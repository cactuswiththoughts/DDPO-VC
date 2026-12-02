import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import wavfile
from tqdm import tqdm


def combine(wav_list):
    dur = sorted(wav_list, key=lambda x:x[-1], reverse=True)[0][-1]
    # print(wav_list)  # XXX
    combined_wav = np.zeros(dur)
    print(dur)  # XXX
    starts = []
    ends = []
    for wav_path, start, end in wav_list:
        starts.append(start)
        ends.append(end)
        sr, wav = wavfile.read(wav_path)
        combined_wav[start:start+wav.shape[-1]] = wav
    return combined_wav, sr, starts, ends 

parser = argparse.ArgumentParser()
parser.add_argument('--csv', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/RewardGuidedFictitiousVC/reward_guided_fvc/exp/rl_diffvc_fhs/test_2class/test.csv')
parser.add_argument('--meta', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/RewardGuidedFictitiousVC/reward_guided_fvc/exp/rl_diffvc_fhs/test_2class/test')
parser.add_argument('--out-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/RewardGuidedFictitiousVC/reward_guided_fvc/exp/rl_diffvc_fhs/test_2class/combined')
args = parser.parse_args()

df = pd.read_csv(args.csv)
out_path = Path(args.out_path)
out_path.mkdir(parents=True, exist_ok=True)

cur_id = ''
wav_list = []
sr = None
with open(args.out_path+'.tsv', 'w') as f_out_tsv:
    print(args.out_path, file=f_out_tsv)
    for wav_path in tqdm(df['converted']):
        wav_id, time_stamp = Path(wav_path).stem.split('__')
        start, end = list(map(int, time_stamp.split('_')))
        if wav_id != cur_id:
            if len(wav_list):
                combined_wav, sr, starts, ends = combine(wav_list)
                wavfile.write(str(out_path / f'{cur_id}.wav'), sr, combined_wav)
                for s, e in zip(starts, ends):
                    print(f'{cur_id}.wav\t{s}\t{e}', file=f_out_tsv)
            wav_list = []
            cur_id = wav_id
        wav_list.append([wav_path, start, end])

    combined_wav, sr, starts, ends = combine(wav_list)
    wavfile.write(out_path / f'{wav_id}.wav', sr, combined_wav)
    for s, e in zip(starts, ends):
        print(f'{wav_id}.wav\t{s}\t{e}', file=f_out_tsv)
