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
import pickle as pkl
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_curve
from tqdm import tqdm

import params
from adress_data import ADReSS, ADReSSTriplet
from model.vc import RLDiffVC
from model.utils import MelSpectrogramFixed
from model.classifier import EfficientNetClassifier, WhisperMLPClassifier, ECAPASpeakerVerifier
from utils.hubconf import wavlm_large
from utils.utils import save_audio, load_checkpoint, path2pools, get_hparams_from_dir, get_hparams_from_file, get_mel, save_plot 
sys.path.append('hifi-gan/')
from vocoder.hifigan import HiFi 
DOWNSAMPLE_FACTOR=320
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_wavlm = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
device_dc = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')  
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
                seg = F.pad(seg, (0, n_pad), mode="constant", value=0)
                mel = mel_fn(seg)[...,:-1]
                feat_length = mel.shape[-1] * seg.new_ones(1).long()
                if seg.shape[-1] < 8400:
                    segs_converted.append(seg)
                    mels_converted.append(mel)
                    continue

                feat = model.get_features(seg.to(device_wavlm)).to(device)
                _, mel_converted = model(mel, feat, feat_length, mel, feat_length, n_timesteps=100)
                mel_converted = mel_converted.squeeze(0)
                wav_converted = vocoder(mel_converted.to(device_wavlm)).squeeze().to(device)

                segs_converted.append(wav_converted)
                mels_converted.append(mel_converted)
      
        wav_converted = torch.cat(segs_converted, dim=-1)
        mel_converted = torch.cat(mels_converted, dim=-1)[...,:-1]

        wav_converted = pad_or_truncate(wav_converted, wav.shape[-1])
        mel_converted = pad_or_truncate(mel_converted, feat_length)
      
        save_audio(out_wav_path, sampling_rate, wav_converted)
        save_plot(mel_converted.squeeze().cpu(), f'{out_wav_path.parent}/{out_wav_path.stem}.png')
    else:
        wav_converted = torchaudio.load(str(out_wav_path))[0].squeeze(0).to(device)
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
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, similarities, pos_label=1)
    fnr = 1 - tpr

    # Find the threshold where FPR equals FNR
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    
    return eer


parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
parser.add_argument('--hifigan_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/vocoder')
parser.add_argument('--target_speakers')
parser.add_argument('--num_all_per_class', type=int, default=400)
parser.add_argument('--segment_sec', type=float, default=30)
parser.add_argument('--exp_dir', default='exp/knn-diffvc_libritts')
parser.add_argument('--classifier_dir', default='')
parser.add_argument('--classifier_type', default='whisper')
parser.add_argument('--ckpt_name', default='ddpo_vc')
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
if not len(classifier_dir):
    classifier_dir = exp_dir

print('Initializing data loaders...', flush=True)
tgt_wav_dir = Path(manifest_dir)
raw_test_set = ADReSS(manifest_dir, args.split, tgt_spks=args.target_speakers.split(','))
test_set = ADReSSTriplet(raw_test_set)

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

model.load_state_dict(torch.load(ckpt_path))
print(f'Finish initializing and loading models from {ckpt_path} in {time.time()-begin_time}s', flush=True)
print('Decoder:', flush=True)
print(model.decoder)
print('Number of parameters = %.2fm\n' % (model.decoder.nparams/1e6), flush=True)

model.wavlm = model.wavlm.to(device_wavlm)

model.eval()

hps = get_hparams_from_file(str(Path(hifigan_dir) / 'config.json'))
vocoder = HiFi(hps.data.n_mel_channels, hps.train.segment_size // hps.data.hop_length, **hps.model).to(device_wavlm)
vocoder.load_state_dict(torch.load(str(Path(hifigan_dir) / 'voc_hifigan.pth'))['model'])
vocoder.eval().dec.remove_weight_norm()

data_dict = {'speech_path': [], 'converted': [], 'id': [], 'dementia_label': []}
spk_count = defaultdict(int)
part_size = int(len(test_set) // args.n_parts) 

# Load dementia classifier
print(Path(classifier_dir) / 'dementia_classifier.pt', args.classifier_type)
if (Path(classifier_dir) / 'dementia_classifier.pt').exists():
    if args.classifier_type == 'whisper':
        # from train_whisper_classifier_adress import train_classifier, compute_dementia_scores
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
spk_pair_labels = []

spk_embeds = {'labels': [], 'embeds': []}
print(test_set[0])
print(f'Classifier type: {args.classifier_type}')
for i, item in tqdm(enumerate(test_set), total=len(test_set)):
    #if (i < part_size * args.part) or (i >= part_size * (args.part+1)):
    #    continue
    wav_path = test_set.ds.data[i][0]
    wav_fn = Path(wav_path).name
    wav = item['wav'].to(device)
    mel = mel_fn(wav).to(device)
    save_plot(mel.squeeze().cpu(), Path(out_dir) / "original" / f"{Path(wav_path).stem}.png")

    wav_pos = item['wav_pos'].to(device)
    wav_neg = item['wav_neg'].to(device)
    feat_length = torch.LongTensor([item['feature_length']]).to(device)
    label = item['dementia_label']
    _, i_pos, i_neg = item['triplet_idxs']

    begin_time = time.time()
    spk = item['speaker_label']
    in_wav_path = Path(out_dir) / 'original' / wav_fn
    out_wav_path = Path(out_dir) / 'deid' / wav_fn
    data_dict['id'].append(spk)
    data_dict['speech_path'].append(str(in_wav_path))
    data_dict['converted'].append(str(out_wav_path))
    data_dict['dementia_label'].append(str(label))
    if not in_wav_path.exists():
        save_audio(in_wav_path, sampling_rate, wav)

    with torch.no_grad():
        wav_converted, mel_converted = load_or_generate(wav, out_wav_path, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)

        pos_wav_path = test_set.ds.data[i_pos][0]
        pos_wav_fn = Path(pos_wav_path).name
        wav_pos_converted, mel_pos_converted = load_or_generate(wav_pos, Path(out_dir) / 'deid' / pos_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec)
  
        neg_wav_path = test_set.ds.data[i_neg][0]
        neg_wav_fn = Path(neg_wav_path).name
        wav_neg_converted, mel_neg_converted = load_or_generate(wav_neg, Path(out_dir) / 'deid' / neg_wav_fn, model, mel_fn, vocoder, sampling_rate=sampling_rate, segment_sec=args.segment_sec) 

        # Dementia prediction
        mel_converted = mel_converted.to(device_dc)
        feat_length = feat_length.to(device_dc)
        if args.classifier_type == 'whisper':
            logit = dementia_model(wav_converted, feat_length).squeeze()
        else:
            # logit = dementia_model(mel.to(device_dc).squeeze().unsqueeze(0), feat_length).squeeze()
            logit = dementia_model(mel_converted.unsqueeze(0), feat_length).squeeze()
        pred_label = (logit > 0).long().squeeze()
        # XXX pred_scores_dict[wav_path].append(logit.sigmoid().detach().cpu().numpy())
        #pred_labels_dict[wav_path].append(pred_label.detach().cpu().numpy())
        #gold_labels_dict[wav_path].append(label)
        pred_scores_dict[spk].append(logit.sigmoid().detach().cpu().numpy())
        pred_labels_dict[spk].append(pred_label.detach().cpu().numpy())
        gold_labels_dict[spk].append(label)

        # Speaker verification
        sim1 = speaker_model(wav_converted.to(device_dc), wav_pos_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        sim2 = speaker_model(wav_converted.to(device_dc), wav_neg_converted.to(device_dc)).squeeze().detach().cpu().numpy()
        
        spk_embed_converted = speaker_model.classifier.encode_batch(wav_converted.to(device_dc))
        spk_embeds['labels'].append(spk)
        spk_embeds['embeds'].append(spk_embed_converted.detach().cpu().numpy())

        similarities.extend([sim1, sim2])
        spk_pair_labels.extend([1, 0])

        if (i + 1) % 50 == 0:
            # Dementia classification scores 
            res = compute_dementia_scores(pred_labels_dict, pred_scores_dict, gold_labels_dict)

            # Speaker verification scores
            eer = compute_eer(similarities, spk_pair_labels)
        
            res['eer'] = eer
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
