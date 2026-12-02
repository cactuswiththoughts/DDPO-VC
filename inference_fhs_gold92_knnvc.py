import argparse
import json
import os
import random
import sys
import time

import torch
import torchaudio
import torch.nn as nn
import torch.nn.functional as F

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
from train_classifier_fhs import train_classifier, compute_dementia_scores
from utils.hubconf import wavlm_large
from utils.utils import save_audio, load_checkpoint, path2pools, get_hparams_from_dir, get_hparams_from_file, get_embed_from_npy, load_hifigan, save_plot
DOWNSAMPLE_FACTOR=320
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_wavlm = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_dc = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  
print('Running on ' + str(device))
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


def compute_eer(similarities, labels):
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, similarities, pos_label=1)
    fnr = 1 - tpr

    # Find the threshold where FPR equals FNR
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    
    return eer


def load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=16000, segment_sec=30, match_sets=None):
    if not out_wav_path.exists():
        query_seq = model.get_features(wav, vad_trigger_level=0)
        wav_converted = model.match(query_seq, match_sets).to(device)
        mel_converted = mel_fn(wav_converted)[...,:-1]
        save_audio(out_wav_path, sampling_rate, wav_converted)
        save_plot(mel_converted.squeeze().cpu(), f'{out_wav_path.parent}/{out_wav_path.stem}.png')

    else:
        wav_converted = torchaudio.load(str(out_wav_path))[0].squeeze(0).to(device)
        mel_converted = mel_fn(wav_converted)[...,:-1]

    return wav_converted, mel_converted


parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
parser.add_argument('--hifigan_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/knn-fvc/ckpts/hifigan')
parser.add_argument('--tgt_wav_dir', default='')
parser.add_argument('--target_speakers')
parser.add_argument('--num_all_per_class', type=int, default=400)
parser.add_argument('--segment_sec', type=float, default=30)
parser.add_argument('--exp_dir', default='exp/knn-diffvc_libritts')
parser.add_argument('--split', default='test')
parser.add_argument('--n_class', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--part', type=int, default=0)
parser.add_argument('--n_parts', type=int, default=1)
parser.add_argument('--out_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_knnvc/0-4437')
args = parser.parse_args()

manifest_dir = args.manifest_dir
hifigan_dir = args.hifigan_dir
exp_dir = args.exp_dir
out_dir = args.out_dir
(Path(out_dir) / 'original').mkdir(parents=True, exist_ok=True)
(Path(out_dir) / 'deid').mkdir(parents=True, exist_ok=True)

n_mels = params.n_mels
sampling_rate = params.sampling_rate
n_fft = params.n_fft
hop_size = params.hop_size
f_max = params.f_max

synthesis_layer = params.synthesis_layer
matching_layer = params.matching_layer

random_seed = params.seed

SYNTH_WEIGHTINGS = F.one_hot(torch.tensor(synthesis_layer), num_classes=25).float().to(device_wavlm)[:, None]
MATCH_WEIGHTINGS = F.one_hot(torch.tensor(matching_layer), num_classes=25).float().to(device_wavlm)[:, None]
match_sets = []
tgt_wav_dir = Path(args.tgt_wav_dir)
tgt_spks = args.target_speakers.split(',')

wavlm = wavlm_large(pretrained=True, progress=True, device=device_wavlm) 
for tgt_spk in tgt_spks:
    match_pool, synth_pool = path2pools(
        tgt_wav_dir / tgt_spk, wavlm, MATCH_WEIGHTINGS, SYNTH_WEIGHTINGS, device_wavlm,
    )
    match_sets.append(match_pool)
match_sets = torch.cat(match_sets)
print('match_sets.shape:', match_sets.shape)
print(f'Finish loading target speaker pools', flush=True)

print(f"Matching weightings: {MATCH_WEIGHTINGS.squeeze()}\nSynthesis weightings: {SYNTH_WEIGHTINGS.squeeze()}")

torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

os.makedirs(exp_dir, exist_ok=True)

print('Initializing data loaders...', flush=True)
tgt_wav_dir = Path(manifest_dir)
raw_test_set = FHSGoldDataset(folder=manifest_dir, split=args.split, speakers=['Participant'], merge_dur=10)
test_set = FHSGoldTriplet(raw_test_set)

data_dict = {'speech_path': [], 'converted': [], 'id': [], 'dementia_label': []}
spk_count = defaultdict(int)
part_size = int(len(test_set) // args.n_parts) 

# Load dementia classifier
if (Path(exp_dir) / 'dementia_classifier.pt').exists():
    dementia_model = WhisperMLPClassifier('small', device=device_dc).to(device_dc)
    dementia_model.load_state_dict(torch.load(str(Path(exp_dir) / 'dementia_classifier.pt'))) 
else:
    dementia_model = train_classifier(args) 

# Load ECAPA-TDNN speaker verifier
speaker_model = ECAPASpeakerVerifier(device_dc)

pred_scores_dict = defaultdict(list)
pred_labels_dict = defaultdict(list)
gold_labels_dict = defaultdict(list)
similarities = []
orig_similarities = []
spk_pair_labels = []

model = torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True, trust_repo=True, pretrained=True)
vocoder = None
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

spk_embeds = {'labels': [], 'embeds': []}
print(test_set[0])
for i, item in tqdm(enumerate(test_set), total=len(test_set)):
    wav = item['wav'].to(device)
    wav_pos = item['wav_pos'].to(device)
    wav_neg = item['wav_neg'].to(device)
    feat_length = torch.LongTensor([item['feature_length']]).to(device)
    label = item['dementia_label']
    _, i_pos, i_neg = item['triplet_idxs']

    begin_time = time.time()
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
        wav_converted, mel_converted = load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec, match_sets=match_sets)

        pos_start, pos_end, pos_wav_paths, _, _ = test_set.ds.wav_list[i_pos]
        pos_wav_fn = Path(pos_wav_paths[0]).stem+f'__{pos_start}_{pos_end}.wav'
        wav_pos_converted, mel_pos_converted = load_or_generate(wav_pos, Path(out_dir) / 'deid' / pos_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec, match_sets=match_sets)
 
        neg_start, neg_end, neg_wav_paths, _, _ = test_set.ds.wav_list[i_neg]
        neg_wav_fn = Path(neg_wav_paths[0]).stem+f'__{neg_start}_{neg_end}.wav'
        wav_neg_converted, mel_neg_converted = load_or_generate(wav_neg, Path(out_dir) / 'deid' / neg_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec, match_sets=match_sets) 

        # Dementia prediction
        mel_converted = mel_converted.to(device_dc)
        feat_length = feat_length.to(device_dc)
        logit = dementia_model(wav_converted.to(device_dc), feat_length).squeeze()
        pred_label = (logit > 0).long().squeeze()
        pred_scores_dict[wav_paths[0]].append(logit.sigmoid().detach().cpu().numpy())
        pred_labels_dict[wav_paths[0]].append(pred_label.detach().cpu().numpy())
        gold_labels_dict[wav_paths[0]].append(label)
        
        # Speaker verification
        sim1 = speaker_model(wav_converted.to(device_dc), wav_pos_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        sim2 = speaker_model(wav_converted.to(device_dc), wav_neg_converted.to(device_dc)).squeeze().detach().cpu().numpy()

        orig_sim1 = speaker_model(wav.to(device_dc), wav_pos.to(device_dc)).squeeze().detach().cpu().numpy()
        orig_sim2 = speaker_model(wav.to(device_dc), wav_neg.to(device_dc)).squeeze().detach().cpu().numpy()

        similarities.extend([sim1, sim2])
        orig_similarities.extend([orig_sim1, orig_sim2])
        spk_pair_labels.extend([1, 0])

        if (i + 1) % 50 == 0:
            # Dementia classification scores
            res = compute_dementia_scores(pred_labels_dict, pred_scores_dict, gold_labels_dict)

            # Speaker verification scores
            eer = compute_eer(similarities, spk_pair_labels)
            orig_eer = compute_eer(orig_similarities, spk_pair_labels)

            res['eer'] = eer
            res['orig_eer'] = orig_eer
            res['step'] = i
            with open(Path(out_dir) / 'results.jsonl', 'a') as f_res:
                print(json.dumps(res), file=f_res)
            print(res, flush=True)

# Dementia classification scores 
res = compute_dementia_scores(pred_labels_dict, pred_scores_dict, gold_labels_dict)

# Speaker verification scores
eer = compute_eer(similarities, spk_pair_labels)

res['eer'] = eer
res['step'] = i
with open(Path(out_dir) / 'results.jsonl', 'a') as f_res:
    print(json.dumps(res), file=f_res)

with open(Path(out_dir) / f'../{args.split}.tsv', 'w') as f_tsv,\
    open(Path(out_dir) / f'../{args.split}.lbl', 'w') as f_lbl:
    print('./', file=f_tsv)
    for fn, lbl in zip(data_dict['converted'], data_dict['dementia_label']):
        print(fn, file=f_tsv)
        print(lbl, file=f_lbl)

df = pd.DataFrame(data_dict)
df.to_csv(str(Path(out_dir) / 'deid' / f'{args.split}.csv'))
