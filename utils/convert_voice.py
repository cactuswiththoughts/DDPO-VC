import argparse
import os
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from hubconf import wavlm_large
from pathlib import Path
from tqdm import tqdm

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

import params
from data import VCDecDataset

from model.vc import KNeighborsDiffVC
from utils import save_plot, save_audio, load_hifigan, path2pools, get_embed_from_npy


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wav_path', default='./exp/knn-diffvc_libritts/original_3276.wav')
    parser.add_argument('--out_path', default='converted.wav')
    parser.add_argument('--exp_dir', default='./exp/knn-diffvc_libritts')
    parser.add_argument('--tgt_wav_dir', default='../data/libritts/target_speaker_wavs')
    parser.add_argument('--hifigan_dir', default='./hifigan')
    parser.add_argument('--max_pool_dur', type=int, default=30)
    return parser

def set_seed_and_device(random_seed):
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)
    # XXX device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'
    print('Running on ' + str(device))
    return device

def load_checkpoint(
        ckpt_path, hifigan_dir, tgt_wav_dir, 
        tgt_spks=['6209', '8088', '1088', '6147', '40'],
        device='cuda'):
    n_feat = params.n_feat
    sampling_rate = params.sampling_rate
    synthesis_layer = params.synthesis_layer
    matching_layer = params.matching_layer
     
    dec_dim = params.dec_dim
    spk_dim = params.spk_dim
    use_ref_t = params.use_ref_t
    beta_min = params.beta_min
    beta_max = params.beta_max

    SYNTH_WEIGHTINGS = F.one_hot(torch.tensor(synthesis_layer), num_classes=25).float().to(device)[:, None]
    MATCH_WEIGHTINGS = F.one_hot(torch.tensor(matching_layer), num_classes=25).float().to(device)[:, None]
    print(f"Matching weightings: {MATCH_WEIGHTINGS.squeeze()}\nSynthesis weightings: {SYNTH_WEIGHTINGS.squeeze()}")

    print("Loading wavlm", flush=True)
    begin_time = time.time()
    wavlm = wavlm_large(pretrained=True, progress=True, device=device)
    print(f'Finish loading wavlm in {time.time()-begin_time}s', flush=True)

    print('Loading hifigan', flush=True)
    begin_time = time.time()
    hifigan, hifigan_cfg = load_hifigan(hifigan_dir)
    hifigan = hifigan.to(device)
    print(f'Finish loading hifigan in {time.time()-begin_time}s', flush=True)

    print('Loading target speaker pools...', flush=True)
    begin_time = time.time()
    match_sets = []
    for tgt_spk in tgt_spks:
        match_pool, synth_pool = path2pools(
            Path(tgt_wav_dir) / tgt_spk, wavlm, MATCH_WEIGHTINGS, SYNTH_WEIGHTINGS, device,
        )
        match_sets.append(match_pool)
    print(f'Finish loading target speaker pools in {time.time()-begin_time}s', flush=True)

    print('Initializing and loading KNN-DiffVC...', flush=True)
    begin_time = time.time()
    model = KNeighborsDiffVC(
        wavlm, match_sets, 
        n_feat, spk_dim, use_ref_t, dec_dim, 
        beta_min, beta_max, device=device,
        speaker_information_layer=matching_layer,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path))
    print(f'Finish initializing and loading KNN-DiffVC in {time.time()-begin_time}s', flush=True)
    print('Decoder:', flush=True)
    print(model.decoder)
    print('Number of parameters = %.2fm\n' % (model.decoder.nparams/1e6), flush=True)
    model.eval()
    return model, hifigan, match_sets

def main():
    parser = get_parser()
    args = parser.parse_args()

    wav_path = args.wav_path
    device = set_seed_and_device(params.seed)

    begin_time = time.time()
    ckpt_path = Path(args.exp_dir) / 'vc.pt'
    model, hifigan, match_sets = load_checkpoint(
        ckpt_path, 
        tgt_wav_dir=args.tgt_wav_dir,
        hifigan_dir=args.hifigan_dir,
        device=device,
    )
    wav, sr = torchaudio.load(wav_path)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=16000)

    print('Compute input features ...')
    begin_time = time.time()
    feat = model.get_features(wav)
    print(f'Takes {time.time() - begin_time}s to load features', flush=True)

    print('Compute de-id features ...')
    begin_time = time.time()
    _, seq_len, n_feat = feat.shape
    matched_feat = model.match(feat.reshape(-1, n_feat), match_sets, topk=4, return_type='feat')
    matched_feat = matched_feat.reshape(-1, seq_len, len(match_sets), n_feat)
    pooled_feat = model.attention(
        matched_feat.clone().mean(1, keepdim=True), matched_feat.clone())
    print(f'Takes {time.time() - begin_time}s to load features', flush=True)

    print('Convert features to audio ...')
    begin_time = time.time()
    audio = hifigan(pooled_feat).squeeze(1)
    save_audio(args.out_path, sr, audio)
    print(f'Takes {time.time() - begin_time}s to convert features to audio', flush=True)

if __name__ == '__main__':
    main()
