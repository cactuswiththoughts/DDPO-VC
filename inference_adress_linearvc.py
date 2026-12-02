import argparse
import functools
import json
import random
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

import numpy as np
import pandas as pd
import pickle as pkl
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_curve
from tqdm import tqdm

import params
from adress_data import ADReSS, ADReSSTriplet
from linearvc.linearvc import LinearVC
from model.classifier import EfficientNetClassifier, WhisperMLPClassifier, ECAPASpeakerVerifier
from train_classifier_fhs import train_classifier, compute_dementia_scores
from model.utils import MelSpectrogramFixed
from utils.utils import save_audio, load_checkpoint, path2pools, get_hparams_from_dir, get_hparams_from_file, get_mel, save_plot 
DOWNSAMPLE_FACTOR=320
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_wavlm = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_dc = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  
print('Running on ' + str(device))


def compute_eer(similarities, labels):
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, similarities, pos_label=1)
    fnr = 1 - tpr

    # Find the threshold where FPR equals FNR
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    
    return eer


def load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=16000, segment_sec=30):
    if not out_wav_path.exists():
        wav_converted = model(wav).to(device)
        mel_converted = mel_fn(wav_converted)[...,:-1]
        save_audio(out_wav_path, sampling_rate, wav_converted)
        save_plot(mel_converted.squeeze().cpu(), f'{out_wav_path.parent}/{out_wav_path.stem}.png')
    else:
        wav_converted = torchaudio.load(str(out_wav_path))[0].squeeze(0).to(device)
        mel_converted = mel_fn(wav_converted)[...,:-1]

    return wav_converted, mel_converted


parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
parser.add_argument('--hifigan_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/vocoder')
parser.add_argument('--target_speakers')
parser.add_argument('--num_all_per_class', type=int, default=400)
parser.add_argument('--segment_sec', type=float, default=30)
parser.add_argument('--exp_dir', default='exp/knn-diffvc_libritts')
parser.add_argument('--classifier_dir', default='')
parser.add_argument('--classifier_type', default='whisper')
parser.add_argument('--ckpt_name', default='vc')
parser.add_argument('--split', default='test')
parser.add_argument('--n_class', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--part', type=int, default=0)
parser.add_argument('--n_parts', type=int, default=1)
parser.add_argument('--out_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs/test_400')

args = parser.parse_args()
manifest_dir = args.manifest_dir
hifigan_dir = args.hifigan_dir
exp_dir = args.exp_dir
classifier_dir = args.classifier_dir
out_dir = args.out_dir
ckpt_path = str(Path(exp_dir) / args.ckpt_name)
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

torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

os.makedirs(exp_dir, exist_ok=True)

print('Initializing data loaders...', flush=True)
tgt_wav_dir = Path(manifest_dir)
raw_test_set = ADReSS(manifest_dir, args.split, tgt_spks=args.target_speakers.split(','))
test_set = ADReSSTriplet(raw_test_set)

data_dict = {'speech_path': [], 'converted': [], 'id': [], 'dementia_label': []}
spk_count = defaultdict(int)
part_size = int(len(test_set) // args.n_parts) 

# Load dementia classifier
print(Path(classifier_dir) / 'dementia_classifier.pt', args.classifier_type)
if (Path(classifier_dir) / 'dementia_classifier.pt').exists():
    if args.classifier_type == 'whisper':
        from train_whisper_classifier_adress_fhs import train_classifier, compute_dementia_scores
        dementia_model = WhisperMLPClassifier('small', device=device_dc).to(device_dc)
    else:
        from train_classifier_adress import train_classifier, compute_dementia_scores
        dementia_model = EfficientNetClassifier().to(device_dc)
    dementia_model.load_state_dict(torch.load(str(Path(classifier_dir) / 'dementia_classifier.pt'))) 
else:
    if args.classifier_type == 'whisper':
        from train_whisper_classifier_adress import train_classifier, compute_dementia_scores
        dementia_model = train_classifier(args) 
    else:
        from train_classifier_adress import train_classifier, compute_dementia_scores
        dementia_model = train_classifier(args) 

# Load ECAPA-TDNN speaker verifier
speaker_model = ECAPASpeakerVerifier(device_dc)

pred_scores_dict = defaultdict(list)
pred_labels_dict = defaultdict(list)
gold_labels_dict = defaultdict(list)
similarities = []
orig_similarities = []
spk_pair_labels = []

print('Initializing LinearVC model...')
wavlm = torch.hub.load(
    "bshall/knn-vc", 
    "wavlm_large", 
    trust_repo=True, 
    progress=True, 
    device=device, 
)
vocoder, _ = torch.hub.load(
    "bshall/knn-vc",
    "hifigan_wavlm",
    trust_repo=True,
    prematched=True,
    progress=True,
    device=device,
)
linearvc_model = LinearVC(wavlm, vocoder, device) 

print('Estimate content and style subspaces ...')
source_wavs = [Path(d[0]) for d in raw_test_set.data]*len(raw_test_set.converted_data)
target_wavs = [Path(d[0]) for spk, ds in sorted(raw_test_set.converted_data.items()) for d in ds]
if not (Path(out_dir) / 'W.pt').exists():
    W = linearvc_model.get_projmat(
        source_wavs,
        target_wavs,
        parallel=True,  # enable if parallel
        vad=False,
    )
    torch.save(W, str(Path(out_dir) / 'W.pt'))
else:
    W = torch.load(str(Path(out_dir) / 'W.pt'))

model = functools.partial(linearvc_model.project_and_vocode, W=W)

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
    wav_path = test_set.ds.data[i][0]
    wav_fn = Path(wav_path).name
    in_wav_path = Path(out_dir) / 'original' / wav_fn
    out_wav_path = Path(out_dir) / 'deid' / wav_fn
    data_dict['id'].append(spk)
    data_dict['speech_path'].append(str(in_wav_path))
    data_dict['converted'].append(str(out_wav_path))
    data_dict['dementia_label'].append(str(label))
    if not in_wav_path.exists():
        save_audio(in_wav_path, sampling_rate, wav)

    with torch.no_grad():
        features = linearvc_model.get_features(in_wav_path)
        wav_converted, mel_converted = load_or_generate(features, out_wav_path, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)

        pos_wav_path = test_set.ds.data[i_pos][0]
        pos_features = linearvc_model.get_features(pos_wav_path)
        pos_wav_fn = Path(pos_wav_path).name
        wav_pos_converted, mel_pos_converted = load_or_generate(pos_features, Path(out_dir) / 'deid' / pos_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)

        neg_wav_path = test_set.ds.data[i_neg][0]
        neg_features = linearvc_model.get_features(neg_wav_path)
        neg_wav_fn = Path(neg_wav_path).name
        wav_neg_converted, mel_neg_converted = load_or_generate(neg_features, Path(out_dir) / 'deid' / neg_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec) 

        # Dementia prediction
        mel_converted = mel_converted.to(device_dc)
        feat_length = feat_length.to(device_dc)
        if args.classifier_type == 'whisper':
            logit = dementia_model(wav_converted, feat_length).squeeze()
        else:
            logit = dementia_model(mel_converted.unsqueeze(0), feat_length).squeeze()
        pred_label = (logit > 0).long().squeeze()
        #pred_scores_dict[wav_path].append(logit.sigmoid().detach().cpu().numpy())
        #pred_labels_dict[wav_path].append(pred_label.detach().cpu().numpy())
        #gold_labels_dict[wav_path].append(label)
        pred_scores_dict[spk].append(logit.sigmoid().detach().cpu().numpy())
        pred_labels_dict[spk].append(pred_label.detach().cpu().numpy())
        gold_labels_dict[spk].append(label)

        # Speaker verification
        sim1 = speaker_model(wav_converted.to(device_dc), wav_pos_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        sim2 = speaker_model(wav_converted.to(device_dc), wav_neg_converted.to(device_dc)).squeeze().detach().cpu().numpy()

        orig_sim1 = speaker_model(wav.to(device_dc), wav_pos.to(device_dc)).squeeze().detach().cpu().numpy()
        orig_sim2 = speaker_model(wav.to(device_dc), wav_neg.to(device_dc)).squeeze().detach().cpu().numpy()

        spk_embed_converted = speaker_model.classifier.encode_batch(wav_converted.to(device_dc))
        spk_embeds['labels'].append(spk)
        spk_embeds['embeds'].append(spk_embed_converted.detach().cpu().numpy())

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
            res['n_sample'] = i
            with open(Path(out_dir) / 'results.jsonl', 'a') as f_res:
                print(json.dumps(res), file=f_res)
            print(res, flush=True)

with open(Path(out_dir) / 'spk_embeds.pkl', 'wb') as f_pkl:
    pkl.dump(spk_embeds, f_pkl)

# Dementia classification scores 
res = compute_dementia_scores(pred_labels_dict, pred_scores_dict, gold_labels_dict)

# Speaker verification scores
eer = compute_eer(similarities, spk_pair_labels)

res['eer'] = eer
res['n_sample'] = i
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
