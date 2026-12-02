import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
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
from model.classifier import EfficientNetClassifier, ECAPASpeakerVerifier
from train_classifier_fhs import train_classifier, compute_dementia_scores
from utils.hubconf import wavlm_large
from utils.utils import save_audio, load_checkpoint, path2pools, get_hparams_from_dir, get_hparams_from_file, get_embed_from_npy, load_hifigan
sys.path.append('hifi-gan/')
from vocoder.hifigan import HiFi
DOWNSAMPLE_FACTOR=320





parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92')
parser.add_argument('--target_speaker_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs/target_speaker_wavs')
parser.add_argument('--hifigan_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/knn-fvc/ckpts/hifigan')
parser.add_argument('--target_speakers')
parser.add_argument('--exp_dir', default='exp/knn-diffvc_libritts')
parser.add_argument('--split', default='test')
parser.add_argument('--n_class', type=int, default=2)
parser.add_argument('--out_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92/all_knn-diffvc')
parser.add_argument('--part', type=int, default=0)
parser.add_argument('--n_parts', type=int, default=10)

args = parser.parse_args()
manifest_dir = args.manifest_dir
exp_dir = args.exp_dir
out_dir = args.out_dir
(Path(out_dir) / 'original').mkdir(parents=True, exist_ok=True)
(Path(out_dir) / 'deid_knnvc').mkdir(parents=True, exist_ok=True)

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
batch_size = 32
learning_rate = 1e-4
save_every = 1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Running on ' + str(device))

SYNTH_WEIGHTINGS = F.one_hot(torch.tensor(synthesis_layer), num_classes=25).float().to(device)[:, None]
MATCH_WEIGHTINGS = F.one_hot(torch.tensor(matching_layer), num_classes=25).float().to(device)[:, None]

print(f"Matching weightings: {MATCH_WEIGHTINGS.squeeze()}\nSynthesis weightings: {SYNTH_WEIGHTINGS.squeeze()}")

torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

os.makedirs(exp_dir, exist_ok=True)

print('Initializing data loaders...', flush=True)
tgt_wav_dir = Path(args.target_speaker_dir)
test_set = FHSGoldDataset(folder=args.manifest_dir, split=args.split)

mel_fn = MelSpectrogramFixed(
    sample_rate=sampling_rate,
    n_fft=n_fft,
    win_length=n_fft,
    hop_length=hop_size,
    f_min=0,
    f_max=f_max,
    n_mels=n_mels,
    window_fn=torch.hann_window 
).cuda()

print('Loading wavlm', flush=True)
begin_time = time.time()
wavlm = wavlm_large(pretrained=True, progress=True, device=device)
print(f'Finish loading wavlm in {time.time()-begin_time}s', flush=True)

print('Loading target speaker pools...', flush=True)
begin_time = time.time()
tgt_spks = args.target_speakers.split(',')
match_sets = []
for tgt_spk in tgt_spks:
    match_pool, synth_pool = path2pools(
        tgt_wav_dir / tgt_spk, wavlm, MATCH_WEIGHTINGS, SYNTH_WEIGHTINGS, device,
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
        ).cuda()

hifigan_dir = args.hifigan_dir
vocoder, hifigan_cfg = load_hifigan(hifigan_dir)
vocoder = vocoder.cuda()

model.load_state_dict(torch.load(f'{exp_dir}/vc.pt'))
print(f'Finish initializing and loading models from {exp_dir}/vc.pt in {time.time()-begin_time}s', flush=True)
print('Decoder:', flush=True)
print(model.decoder)
print('Number of parameters = %.2fm\n' % (model.decoder.nparams/1e6), flush=True)
model.eval()

data_dict = {'speech_path': [], 'converted': [], 'id': []}
spk_count = defaultdict(int)
part_size = int(len(test_set) // args.n_parts) 
for i, item in tqdm(enumerate(test_set), total=len(test_set)):
#        if not i in [1045, 3276, 4279, 4453, 5063]:
#            continue
    if (i < args.part * part_size) or (i >= (args.part+1) * part_size):
        continue
    print(i, flush=True)
    wav = item['wav'].cuda()
    feat_length = torch.LongTensor([item['feature_length']]).cuda()

    begin_time = time.time()
    spk = item['speaker_label']
    start, end, wav_paths, _, _ = test_set.wav_list[i]
    wav_fn = Path(wav_paths[0]).stem+f'__{start}_{end}.wav'
    in_wav_path = str(Path(out_dir) / 'original' / wav_fn)
#    save_audio(in_wav_path, sampling_rate, wav)
   
    out_wav_path = str(Path(out_dir) / 'deid_knnvc' / wav_fn) 
    data_dict['id'].append(spk)
    data_dict['speech_path'].append(str(in_wav_path))
    data_dict['converted'].append(str(out_wav_path))
    with torch.no_grad():
        feat = model.get_features(wav)
        _, seq_len, n_feat = feat.shape

        matched_feat = model.match(feat.reshape(-1, n_feat), match_sets, topk=4, return_type='feat')
        matched_feat = matched_feat.reshape(-1, seq_len, len(match_sets), n_feat)
        feat_converted = model.attention(
            matched_feat.clone().mean(1, keepdim=True), matched_feat.clone())
        audio = vocoder(feat_converted).squeeze(1)

    save_audio(out_wav_path, sampling_rate, audio)
    print(f'Takes {time.time() - begin_time}s to sample using diffusion process', flush=True)

df = pd.DataFrame(data_dict)
if args.n_parts > 1:
    df.to_csv(str(Path(out_dir) / 'deid_knnvc' / f'{args.split}_{args.part}.csv'))
else:
    df.to_csv(str(Path(out_dir) / 'deid_knnvc' / f'{args.split}.csv'))
