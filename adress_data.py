# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

from collections import defaultdict
import csv
import json
import os
import pandas as pd
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as T
from torch.utils.data import Dataset
from tqdm import tqdm
from pathlib import Path
from params import seed as random_seed
from params import train_frames
DOWNSAMPLE_FACTOR=320


class BaseAudioDataset(Dataset):
    def __init__(self, sample_rate=16000, hop_length=320, n_mels=80):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.multiple = 64 * hop_length  # UNet alignment

    def load_wav(self, fn, start=None, end=None):
        wav, sr = torchaudio.load(fn, normalize=True)
        if start is not None:
            assert end is not None
            wav = wav[:, start:end] 

        if sr != self.sample_rate:
            wav = T.resample(wav, orig_freq=sr, new_freq=self.sample_rate)
        wav, _ = self.pad_to_multiple(wav)
        feat_len = wav.shape[-1] // DOWNSAMPLE_FACTOR - 1
        return wav, feat_len

    def pad_to_multiple(self, x):
        T = x.shape[-1]
        pad = (self.multiple - T % self.multiple) % self.multiple + DOWNSAMPLE_FACTOR
        return F.pad(x, (0, pad)), pad

    def __getitem__(self, idx):
        fn, spk, lbl, _ = self.data[idx]
        wav, feat_len = self.load_wav(fn)

        return {'wav': wav, 'feature_length': feat_len, 'speaker_label': spk, 'dementia_label': lbl}

    def __len__(self):
        return len(self.data)
 
    def collate_fn(self, batch):
        B = len(batch)
        # {'wav': wav, 'feature_length': feat_len, 'speaker_label': spk, 'dementia_label': label}
        wav_list = [sample['wav'] for sample in batch]
        feat_lengths = [sample['feature_length'] for sample in batch]
        spk_labels = [sample['speaker_label'] for sample in batch]
        dementia_labels = [sample['dementia_label'] for sample in batch]
        train_frames = max([sample['wav'].shape[-1] for sample in batch])

        wavs = torch.zeros(B, train_frames, dtype=torch.float32)
        for i, wav in enumerate(wav_list):
            wav_len = wav.shape[-1]
            wavs[i, :wav_len] = wav[...,:wav_len]

        feat_lengths = torch.LongTensor(feat_lengths)
        dementia_labels = torch.LongTensor(dementia_labels)
        
        return {'wavs': wavs, 'feat_lengths': feat_lengths, 'speaker_labels': spk_labels, 'dementia_labels': dementia_labels}


class ADReSS(BaseAudioDataset):
    def __init__(self, data_dir, split, tgt_spks=[], min_sec=1, max_sec=10, sample_rate=16000, hop_length=320):
        super().__init__(sample_rate, hop_length)
        self.multiple = 64 * hop_length 
        self.max_frame = ((max_sec * sample_rate) // self.multiple) * self.multiple
        
        with open(os.path.join(data_dir, f'{split}.tsv'), 'r') as f:
            lines = f.read().strip().split('\n')
            root = lines.pop(0)

        if os.path.exists(os.path.join(data_dir, f'{split}.label')): 
            with open(os.path.join(data_dir, f'{split}.label'), 'r') as f:
                labels = f.read().strip().split('\n')
        else:
            with open(os.path.join(data_dir, f'{split}.lbl'), 'r') as f:
                labels = f.read().strip().split('\n')

        fns = [os.path.join(root, l.strip().split('\t')[0]) for l in lines]
        spks = [Path(fn).name.split('_')[0] for fn in fns]
        durs = [(float(Path(fn).stem.split('_')[2])-float(Path(fn).stem.split('_')[1]))/1000 for fn in fns]
        # Filter out too short/long utterances
        self.data = [(fn, spk, int(lbl), dur) for fn, spk, lbl, dur in zip(fns, spks, labels, durs) if min_sec < dur < max_sec]
        print(f'Keep {len(self.data)} out of {len(fns)} utterances, min sec={min_sec}, max sec={max_sec}')

        self.tgt_spks = tgt_spks
        if len(tgt_spks):
            self.converted_data = {} 
            for tgt_spk in tgt_spks:
                with open(os.path.join(data_dir, tgt_spk, f'{split}.tsv')) as f:
                    lines = f.read().strip().split('\n')
                    new_root = lines.pop(0) 
                    tgt_fns = [Path(l.strip().split('\t')[0]).name for l in lines]
                    tgt_fpaths = [l.strip().split('\t')[0] for l in lines]

                self.converted_data[tgt_spk] = [
                    (os.path.join(new_root, tgt_fpaths[tgt_fns.index(Path(fn).name)]), tgt_spk, int(lbl), dur) 
                    for fn, lbl, dur in zip(fns, labels, durs) if (min_sec < dur < max_sec) and (Path(fn).name in tgt_fns)
                ]

            self.data = [item for item in self.data if Path(item[0]).name in tgt_fns]

        random.seed(random_seed)


class ADReSSTriplet(Dataset):
    def __init__(self, adress_ds):
        self.ds = adress_ds
        self.idxs_by_class = [[idx for idx, (_, _, lbl, _) in enumerate(adress_ds.data) if lbl == i] for i in range(2)]
        print('idxs_by_class:', self.idxs_by_class, flush=True)
        self.idxs_by_spk = {}
        for idx, (_, spk, _, _) in enumerate(adress_ds.data):
            if spk not in self.idxs_by_spk:
                self.idxs_by_spk[spk] = []
            self.idxs_by_spk[spk].append(idx)
    
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        wav = item['wav']
        feat_len = item['feature_length']
        spk = item['speaker_label']
        label = item['dementia_label']

        # Sample positive pair
        idxs = self.idxs_by_spk[spk]
        pos_idx = random.choice(idxs)
        if len(idxs) > 1:
            while pos_idx == idx:
                pos_idx = random.choice(idxs)
        else:
            print(f'Warning: found only one sample for speaker {spk}')

        item_p = self.ds[pos_idx]
        wav_p = item_p['wav']
        feat_len_p = item_p['feature_length']

        # Sample negative pair
        neg_spk = random.choice(sorted(self.idxs_by_spk))
        while neg_spk == spk:
            neg_spk = random.choice(sorted(self.idxs_by_spk))
        neg_idx = random.choice(self.idxs_by_spk[neg_spk])
        item_n = self.ds[neg_idx]
        wav_n = item_n['wav']
        feat_len_n = item_n['feature_length']
        spk_n = item_n['speaker_label']
        label_n = item_n['dementia_label']

        return {
            'wav': wav, 
            'feature_length': feat_len, 
            'speaker_label': spk,
            'dementia_label': label,
            'wav_pos': wav_p,
            'feature_length_pos': feat_len_p,
            'wav_neg': wav_n,
            'feature_length_neg': feat_len_n,
            'speaker_label_neg': spk_n,
            'dementia_label_neg': label_n,
            'triplet_idxs': [idx, pos_idx, neg_idx],
        }

    def collate_fn(self, batch):
        B = len(batch)
        triplet_idxs = [sample['triplet_idxs'] for sample in batch]  
        batch_p = [
            {'wav': sample['wav_pos'],
             'feature_length': sample['feature_length_pos'],
             'speaker_label': sample['speaker_label'],
             'dementia_label': sample['dementia_label']}
            for sample in batch
        ]

        batch_n = [
            {'wav': sample['wav_neg'],
             'feature_length': sample['feature_length_neg'],
             'speaker_label': sample['speaker_label_neg'],
             'dementia_label': sample['dementia_label_neg']}
            for sample in batch
        ]

        collated = self.ds.collate_fn(batch)
        collated_p = self.ds.collate_fn(batch_p)
        collated_n = self.ds.collate_fn(batch_n)
        collated['wavs_pos'] = collated_p['wavs']
        collated['feat_lengths_pos'] = collated_p['feat_lengths']
        collated['wavs_neg'] = collated_n['wavs']
        collated['feat_lengths_neg'] = collated_n['feat_lengths']
        collated['speaker_labels_neg'] = collated_n['speaker_labels']
        collated['dementia_labels_neg'] = collated_n['dementia_labels']
        collated['triplet_idxs'] = triplet_idxs
        return collated


class ADReSSPreferencePairs(Dataset):
    """
    Creates synthetic preference pairs (winner, loser) using ground-truth labels.

    For a minimal setup, we just sample random indices until we get a valid pair.
    """
    def __init__(self, adress_ds):
        self.ds = adress_ds
        self.converted_data = adress_ds.converted_data
        print([len(data) for _, data in self.converted_data.items()], flush=True)
        self.tgt_spks = adress_ds.tgt_spks
        self.sample_rate = adress_ds.sample_rate

        self.idxs_by_class = [[idx for idx, (_, _, lbl, _) in enumerate(adress_ds.data) if lbl == i] for i in range(2)]
        print('idxs_by_class:', self.idxs_by_class, flush=True)
        self.idxs_by_spk = {}
        for idx, (_, spk, _, _) in enumerate(adress_ds.data):
            if spk not in self.idxs_by_spk:
                self.idxs_by_spk[spk] = []
            self.idxs_by_spk[spk].append(idx)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        spk = item['speaker_label']

        # Sample speaker negatives
        tgt_spks = [tgt_spk for tgt_spk in self.tgt_spks if tgt_spk != spk]
        tgt_spk = random.choice(tgt_spks)
        wav_new_spk, sr = torchaudio.load(self.converted_data[tgt_spk][idx][0])
        if sr != self.sample_rate:
            wav_new_spk = T.resample(wav_new_spk, orig_freq=sr, new_freq=self.sample_rate)

        if item['wav'].shape[-1] > wav_new_spk.shape[-1]:
            pad = item['wav'].shape[-1] - wav_new_spk.shape[-1]
            wav_new_spk = F.pad(wav_new_spk, (0, pad))
        elif item['wav'].shape[-1] < wav_new_spk.shape[-1]:
            wav_new_spk = wav_new_spk[...,:item['wav'].shape[-1]]
        item['wav_new_spk'] = wav_new_spk

        return item

    def collate_fn(self, batch):
        B = len(batch)
        
        wav_list = [sample['wav'] for sample in batch]
        wav_new_spk_list = [sample['wav_new_spk'] for sample in batch]
        feat_lengths = [sample['feature_length'] for sample in batch]
        spk_labels = [sample['speaker_label'] for sample in batch]
        dementia_labels = [sample['dementia_label'] for sample in batch]
        train_frames = max([sample['wav'].shape[-1] for sample in batch])

        wavs = torch.zeros(B, train_frames, dtype=torch.float32)
        wavs_new_spk = torch.zeros(B, train_frames, dtype=torch.float32)
        for i, (wav, wav_new_spk) in enumerate(zip(wav_list, wav_new_spk_list)):
            wav_len = wav.shape[-1]
            wavs[i, :wav_len] = wav
            wavs_new_spk[i, :wav_len] = wav_new_spk

        feat_lengths = torch.LongTensor(feat_lengths)
        dementia_labels = torch.LongTensor(dementia_labels)
        
        return {'wavs': wavs, 'wavs_new_spk': wavs_new_spk, 'feat_lengths': feat_lengths, 'speaker_labels': spk_labels, 'dementia_labels': dementia_labels}
