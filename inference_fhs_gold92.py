import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
import torchaudio

import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_curve
from tqdm import tqdm

import params
from fhs_gold92_data import FHSGoldDataset, FHSGoldTriplet
from model.vc import RLDiffVC
from model.utils import MelSpectrogramFixed
from model.classifier import WhisperMLPClassifier, ECAPASpeakerVerifier
from train_classifier_fhs import compute_dementia_scores
from utils.hubconf import wavlm_large
from utils.utils import get_hparams_from_file, path2pools, save_audio, save_plot
from vocoder.hifigan import HiFi

DOWNSAMPLE_FACTOR = 320
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_wavlm = torch.device('cuda:1') if torch.cuda.device_count() > 1 else device
device_dc = device_wavlm
print('Running on ' + str(device))


def load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=16000, segment_sec=30):
    if not out_wav_path.exists():
        wav_len = wav.shape[-1]
        seg_len = int(segment_sec * sampling_rate)
        if wav_len % seg_len == 0:
            n_segs = wav_len // seg_len
        else:
            n_segs = wav_len // seg_len + 1

        with torch.no_grad():
            segs_converted = []
            mels_converted = []
            for seg_idx in range(n_segs):
                seg = wav[...,seg_idx*seg_len:(seg_idx+1)*seg_len]
                n_pad = DOWNSAMPLE_FACTOR - (seg.shape[-1] % DOWNSAMPLE_FACTOR)
                if seg.shape[-1] + n_pad < 9600:
                    n_pad = 9600 - seg.shape[-1]
                seg = F.pad(seg, (0, n_pad), mode="constant", value=0)
                mel = mel_fn(seg)[...,:-1]
                feat_length = mel.shape[-1] * seg.new_ones(1).long()

                feat = model.get_features(seg.to(device_wavlm)).to(device)
                _, mel_converted = model(mel, feat, feat_length, mel, feat_length, n_timesteps=100)
                mel_converted = mel_converted.squeeze(0)
                wav_converted = vocoder(mel_converted.to(device_wavlm)).squeeze().to(device)

                segs_converted.append(wav_converted)
                mels_converted.append(mel_converted)
      
        wav_converted = torch.cat(segs_converted, dim=-1)
        mel_converted = torch.cat(mels_converted, dim=-1)[...,:-1]

        if wav.shape[-1] > 9600:
            wav_converted = pad_or_truncate(wav_converted, wav.shape[-1])
            mel_converted = pad_or_truncate(mel_converted, feat_length)
      
        save_audio(out_wav_path, sampling_rate, wav_converted)
        save_plot(mel_converted.squeeze().cpu(), f'{out_wav_path.parent}/{out_wav_path.stem}.png')
    else:
        wav_converted = torchaudio.load(str(out_wav_path))[0].squeeze(0).to(device)
        if wav_converted.shape[-1] < 9600:
            n_pad = 9600 - wav_converted.shape[-1]
            wav_converted = F.pad(wav_converted, (0, n_pad), mode='constant', value=0)
        mel_converted = mel_fn(wav_converted)[...,:-1]
    
    return wav_converted, mel_converted


def pad_or_truncate(x, l):
    if x.shape[-1] < l:
        pad = l - x.shape[-1]
        x = F.pad(x, (0, pad), mode='constant', value=0)
    elif x.shape[-1] > l:
        x = x[...,:l]
    return x


def compute_eer(similarities, labels):
    fpr, tpr, _ = roc_curve(labels, similarities, pos_label=1)
    fnr = 1 - tpr
    return fpr[np.nanargmin(np.abs(fnr - fpr))]


parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
parser.add_argument('--classifier_dir', default='')
parser.add_argument('--hifigan_dir', default=str(Path(__file__).resolve().parent / 'vocoder'))
parser.add_argument('--target_speakers', required=True)
parser.add_argument('--segment_sec', type=float, default=30)
parser.add_argument('--exp_dir', default='exp/knn-diffvc_libritts')
parser.add_argument('--ckpt_name', default='vc.pt')
parser.add_argument('--split', default='test')
parser.add_argument('--n_class', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--part', type=int, default=0)
parser.add_argument('--n_parts', type=int, default=1)
parser.add_argument('--out_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs/test')

args = parser.parse_args()
if args.n_parts < 1 or not 0 <= args.part < args.n_parts:
    parser.error('--part must be between 0 and --n_parts - 1')

manifest_dir = args.manifest_dir
print(manifest_dir)
hifigan_dir = args.hifigan_dir
exp_dir = args.exp_dir
out_dir = args.out_dir
ckpt_path = Path(exp_dir) / args.ckpt_name
classifier_path = Path(args.classifier_dir or exp_dir) / 'dementia_classifier.pt'
if not classifier_path.is_file():
    parser.error(f'Expected a pretrained Whisper classifier checkpoint at {classifier_path}')

(Path(out_dir) / 'original').mkdir(parents=True, exist_ok=True)
(Path(out_dir) / 'deid').mkdir(parents=True, exist_ok=True)

n_mels = params.n_mels
sampling_rate = params.sampling_rate
n_fft = params.n_fft
hop_size = params.hop_size
f_max = params.f_max

synthesis_layer = params.synthesis_layer
matching_layer = params.matching_layer

dec_dim = params.dec_dim
spk_dim = params.spk_dim
use_ref_t = params.use_ref_t
beta_min = params.beta_min
beta_max = params.beta_max

random_seed = params.seed
test_size = params.test_size

epochs = 110
batch_size = args.batch_size
learning_rate = args.lr
save_every = 1

SYNTH_WEIGHTINGS = F.one_hot(torch.tensor(synthesis_layer), num_classes=25).float().to(device_wavlm)[:, None]
MATCH_WEIGHTINGS = F.one_hot(torch.tensor(matching_layer), num_classes=25).float().to(device_wavlm)[:, None]

print(f"Matching weightings: {MATCH_WEIGHTINGS.squeeze()}\nSynthesis weightings: {SYNTH_WEIGHTINGS.squeeze()}")

torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

os.makedirs(exp_dir, exist_ok=True)

print('Initializing data loaders...', flush=True)
tgt_wav_dir = Path(manifest_dir) / 'target_speaker_wavs'
raw_test_set = FHSGoldDataset(folder=manifest_dir, split=args.split, speakers=['Participant'], merge_dur=10)
test_set = FHSGoldTriplet(raw_test_set)
if args.n_parts > len(test_set):
    parser.error(f'Cannot split {len(test_set)} examples into {args.n_parts} non-empty parts')
part_size, extra_examples = divmod(len(test_set), args.n_parts)
part_start = args.part * part_size + min(args.part, extra_examples)
part_stop = part_start + part_size + (args.part < extra_examples)

mel_fn = MelSpectrogramFixed(
    sample_rate=sampling_rate,
    n_fft=n_fft,
    win_length=n_fft,
    hop_length=hop_size,
    f_min=0,
    f_max=f_max,
    n_mels=n_mels,
    window_fn=torch.hann_window
).to(device)

print('Loading wavlm', flush=True)
begin_time = time.time()
wavlm = wavlm_large(pretrained=True, progress=True, device=device_wavlm)
print(f'Finish loading wavlm in {time.time()-begin_time}s', flush=True)

print('Loading target speaker pools...', flush=True)
begin_time = time.time()
tgt_spks = args.target_speakers.split(',')
match_sets = []
for tgt_spk in tgt_spks:
    match_pool, synth_pool = path2pools(
        tgt_wav_dir / tgt_spk, wavlm, MATCH_WEIGHTINGS, SYNTH_WEIGHTINGS, device_wavlm,
    )
    match_sets.append(match_pool)
print(f'Finish loading target speaker pools in {time.time()-begin_time}s', flush=True)

print('Initializing and loading models...', flush=True)
begin_time = time.time()
model = RLDiffVC(
            wavlm, match_sets, 
            n_mels, spk_dim, use_ref_t, dec_dim, 
            beta_min, beta_max, device=device,
            speaker_information_layer=matching_layer,
            device_wavlm=device_wavlm,
        ).to(device)

model.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
print(f'Finish initializing and loading models from {ckpt_path} in {time.time()-begin_time}s', flush=True)
print('Decoder:', flush=True)
print(model.decoder)
print('Number of parameters = %.2fm\n' % (model.decoder.nparams/1e6), flush=True)

model.wavlm = model.wavlm.to(device_wavlm)

model.eval()

hps = get_hparams_from_file(str(Path(hifigan_dir) / 'config.json'))
vocoder = HiFi(hps.data.n_mel_channels, hps.train.segment_size // hps.data.hop_length, **hps.model).to(device_wavlm)
vocoder.load_state_dict(torch.load(Path(hifigan_dir) / 'voc_hifigan.pth', map_location='cpu', weights_only=True)['model'])
vocoder.eval().dec.remove_weight_norm()

data_dict = {'speech_path': [], 'converted': [], 'id': [], 'dementia_label': []}

# Load dementia classifier
dementia_model = WhisperMLPClassifier('small', device=device_dc).to(device_dc)
dementia_model.load_state_dict(torch.load(classifier_path, map_location='cpu', weights_only=True))
dementia_model.eval()

# Load ECAPA-TDNN speaker verifier
speaker_model = ECAPASpeakerVerifier(device_dc)

pred_scores_dict = defaultdict(list)
pred_labels_dict = defaultdict(list)
orig_pred_scores_dict = defaultdict(list)
orig_pred_labels_dict = defaultdict(list)
gold_labels_dict = defaultdict(list)
similarities = []
orig_similarities = []
spk_pair_labels = []

for i in tqdm(range(part_start, part_stop)):
    item = test_set[i]
    wav = item['wav'].to(device)
    wav_pos = item['wav_pos'].to(device)
    wav_neg = item['wav_neg'].to(device)
    feat_length = torch.LongTensor([item['feature_length']]).to(device)
    label = item['dementia_label']
    _, i_pos, i_neg = item['triplet_idxs']

    spk = item['speaker_label']
    start, end, wav_paths, _, _ = test_set.ds.wav_list[i]
    wav_fn = Path(wav_paths[0]).stem+f'__{start}_{end}.wav'
    in_wav_path = Path(out_dir) / 'original' / wav_fn
    out_wav_path = Path(out_dir) / 'deid' / wav_fn
    data_dict['id'].append(spk)
    data_dict['speech_path'].append(str(in_wav_path))
    data_dict['converted'].append(str(out_wav_path))
    data_dict['dementia_label'].append(str(label))
    if not in_wav_path.exists():
        save_audio(in_wav_path, sampling_rate, wav)

    with torch.no_grad():
        mel = mel_fn(wav)
        save_plot(mel.squeeze().cpu(), f'{in_wav_path.parent}/{in_wav_path.stem}.png')

        wav_converted, _ = load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)

        pos_start, pos_end, pos_wav_paths, _, _ = test_set.ds.wav_list[i_pos]
        pos_wav_fn = Path(pos_wav_paths[0]).stem+f'__{pos_start}_{pos_end}.wav'
        wav_pos_converted, _ = load_or_generate(wav_pos, Path(out_dir) / 'deid' / pos_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)
  
        neg_start, neg_end, neg_wav_paths, _, _ = test_set.ds.wav_list[i_neg]
        neg_wav_fn = Path(neg_wav_paths[0]).stem+f'__{neg_start}_{neg_end}.wav'
        wav_neg_converted, _ = load_or_generate(wav_neg, Path(out_dir) / 'deid' / neg_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)

        # Dementia prediction
        feat_length = feat_length.to(device_dc)
        logit = dementia_model(wav_converted, feat_length).squeeze()
        orig_logit = dementia_model(wav, feat_length).squeeze()
        pred_label = (logit > 0).long().squeeze()
        orig_pred_label = (orig_logit > 0).long().squeeze()
        pred_scores_dict[wav_paths[0]].append(logit.sigmoid().detach().cpu().numpy())
        pred_labels_dict[wav_paths[0]].append(pred_label.detach().cpu().numpy())
        orig_pred_scores_dict[wav_paths[0]].append(orig_logit.sigmoid().detach().cpu().numpy())
        orig_pred_labels_dict[wav_paths[0]].append(orig_pred_label.detach().cpu().numpy())
        gold_labels_dict[wav_paths[0]].append(label)
        
        # Speaker verification
        sim1 = speaker_model(wav_converted.to(device_dc), wav_pos_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        sim2 = speaker_model(wav_converted.to(device_dc), wav_neg_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        orig_sim1 = speaker_model(wav.to(device_dc), wav_pos.to(device_dc)).squeeze().detach().cpu().numpy()
        orig_sim2 = speaker_model(wav.to(device_dc), wav_neg.to(device_dc)).squeeze().detach().cpu().numpy()

        similarities.extend([sim1, sim2])
        orig_similarities.extend([orig_sim1, orig_sim2])
        spk_pair_labels.extend([1, 0])

        if (i - part_start + 1) % 50 == 0 or i + 1 == part_stop:
            res = compute_dementia_scores(pred_labels_dict, pred_scores_dict, gold_labels_dict)
            orig_res = compute_dementia_scores(orig_pred_labels_dict, orig_pred_scores_dict, gold_labels_dict)
            res['eer'] = compute_eer(similarities, spk_pair_labels)
            orig_res['eer'] = compute_eer(orig_similarities, spk_pair_labels)
            res['step'] = i
            orig_res['step'] = i
            with open(Path(out_dir) / 'results.jsonl', 'a') as f_res:
                print(json.dumps(res), file=f_res)
            
            with open(Path(out_dir) / 'orig_results.jsonl', 'a') as f_res:
                print(json.dumps(orig_res), file=f_res)
            print(res, flush=True)

manifest_stem = args.split if args.n_parts == 1 else f'{args.split}_part{args.part}'
with open(Path(out_dir).parent / f'{manifest_stem}.tsv', 'w') as f_tsv, \
    open(Path(out_dir).parent / f'{manifest_stem}.label', 'w') as f_lbl:
    print('./', file=f_tsv)
    for fn, lbl in zip(data_dict['converted'], data_dict['dementia_label']):
        print(fn, file=f_tsv)
        print(lbl, file=f_lbl)

df = pd.DataFrame(data_dict)
df.to_csv(str(Path(out_dir) / 'deid' / f'{args.split}.csv'))
