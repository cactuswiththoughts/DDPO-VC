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
from torch.utils.data import Dataset
from tqdm import tqdm
from pathlib import Path
from params import seed as random_seed
from params import train_frames
DOWNSAMPLE_FACTOR=320


# FHS dataset for training speaker-conditional diffusion-based decoder
class FHSDataset(Dataset):
    def __init__(
            self,
            manifest_dir='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs',
            split='train',
            merge_dur=10,
            n_class=2,
            num_test_per_class=10,
            num_all_per_class=400,
            diarize=True,
            sample_rate=16000,
            roles=['Participant'],
        ):
        self.multiple = 64 * DOWNSAMPLE_FACTOR
        if n_class == 1:
            n_class = 2
        self.n_class = n_class
        print(f'Number of classes: {n_class}, roles: {roles}', flush=True)

        manifest_dir = Path(manifest_dir)
        self.split = split
        self.merge_dur = merge_dur
        self.sample_rate = sample_rate

        data_dict = defaultdict(list)
        
        self.spks = []
        with open(manifest_dir / f'{split}_{num_all_per_class*n_class}.tsv', 'r') as f:
            self.id_dates = []
            wav2lab = {}
            id2wav = {}
            with open(manifest_dir / f'{split}_{num_all_per_class*n_class}.tsv', 'r') as f_tsv,\
                open(manifest_dir / f'{split}_{num_all_per_class*n_class}.lbl', 'r') as f_lbl:
                labels = f_lbl.read().strip().split('\n')
                labels = list(map(int, labels))

                lines = f_tsv.read().strip().split('\n')
                root = lines.pop(0)
                data_dict = defaultdict(list)
                for i, l in tqdm(list(enumerate(lines))):
                    wav_name, start, end = l.strip().split('\t')
                    id_date = Path(wav_name).parent.name
                    label = labels[i]

                    if not id_date in self.id_dates:
                        self.id_dates.append(id_date)
                        wav2lab[id_date] = label
                        id2wav[id_date] = Path(root) / wav_name

            if (manifest_dir / f'{split}_{num_all_per_class*n_class}_diarized_whisper.wrd').exists(): 
                with open(manifest_dir / f'{split}_{num_all_per_class*n_class}_diarized_whisper.wrd', 'r') as f:
                # with open(manifest_dir / f'{split}_{num_all_per_class*n_class}_diarized_whisper_clean.wrd', 'r') as f:
                    lines = f.read().strip().split('\n')
                    for i, l in tqdm(list(enumerate(lines))):
                        if len(l.strip().split('\t')) > 3:
                            wav_name, start, end = l.strip().split('\t')[:3]
                            role = l.strip().split('\t')[3].split(':')[0].strip()
                            if i < 10:
                                print(role)

                            if role not in roles:
                                continue

                            id_date = Path(wav_name).parent.name
                            spk = id_date.split('_')[0]
                            if not spk in self.spks: 
                                self.spks.append(spk)
                            label = wav2lab[id_date]
                           
                            start = int(start)
                            end = int(end)

                            wav_path = id2wav[id_date]
                            data_dict[id_date].append([start, end, [wav_path], label])
            else:
                with open(manifest_dir / f'{split}_{num_all_per_class*n_class}.tsv', 'r') as f_tsv:                    
                    lines = f_tsv.read().strip().split('\n')
                    root = lines.pop(0)
                    data_dict = defaultdict(list)
                    for i, l in tqdm(list(enumerate(lines))):
                        wav_name, start, end = l.strip().split('\t')
                        id_date = Path(wav_name).parent.name
                        spk = id_date.split('_')[0]
                        if not spk in self.spks:
                            self.spks.append(spk)
                        wav_path = id2wav[id_date]
                        label = wav2lab[id_date]
                        data_dict[id_date].append([int(start), int(end), [wav_path], label])

            if merge_dur > 0:
                data_dict = self.merge(data_dict, merge_dur)
            self.wav_list = [x for id_date in self.id_dates for x in data_dict[id_date]]
            print(f'Number of {split} files: {len(self.wav_list)} from {len(data_dict)} recordings', flush=True)

        print("Total number of %s speakers is %d." % (split, len(self.spks)), flush=True) 
        random.seed(random_seed)

    def pad_to_multiple(self, x):
        T = x.shape[-1]
        pad = (self.multiple - T % self.multiple) % self.multiple + DOWNSAMPLE_FACTOR  # Add an additional hop to account for wavLM frame reduction
        return F.pad(x, (0, pad)), pad

    def get_speaker(self, wav_path):
        utt_id = Path(wav_path).stem.replace('-', '_')
        spk = self.spks.index('-'.join(utt_id.split('_')[1:3]))
        return spk

    def get_vc_data(self, audio_info):
        start, end, wav_paths, label = audio_info

        prev_end = 0
        wav_path = wav_paths[0]
        spk = self.get_speaker(wav_path)
        x, sr = torchaudio.load(wav_path)
        x = x[:, start:end]
        if sr != 16000:
            x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=16000)
        
        if x.shape[1] < 50:
            print(f'Warning: utterance too short with length {x.shape[1]}', flush=True)
            x = torch.zeros(1, 16000)

        x, _ = self.pad_to_multiple(x)
        size = x.shape[-1] // DOWNSAMPLE_FACTOR - 1

        x = x.squeeze(0)
        return x, size, spk, label

    def __getitem__(self, index):
        wav, feat_len, spk, label = self.get_vc_data(self.wav_list[index])
        item = {'wav': wav, 'feature_length': feat_len, 'speaker_label': spk, 'dementia_label': label}
        return item

    def __len__(self):
        return len(self.wav_list)

    def merge(self, data_dict, merge_dur):
        new_data_dict = defaultdict(list)
        total = 0
        total_merged = 0
        for id_date in tqdm(list(sorted(data_dict))):
            flist = sorted(data_dict[id_date], key=lambda x:x[0])
            start, end, fns, label = flist[0]
            new_fn = [start, end, fns, label]
            new_flist = []
            for start, end, fns, label in flist[1:]:
                total += 1
                if end - new_fn[0] > merge_dur * 16e3:
                    total_merged += 1
                    new_flist.append(new_fn)
                    if end - start > merge_dur * 16e3:
                        end = int(start + merge_dur * 16e3)
                    new_fn = [start, end, fns, label]
                else:
                    new_fn[1] = end
                    new_fn[2].extend(fns)

            new_flist.append(new_fn)
            # print('new_flist[:5]:', new_flist[:5])
            new_data_dict[id_date].extend(new_flist)
            
        print(f'Created {total_merged} merged files from {total} files', flush=True)
        return new_data_dict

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


class VCDecBatchCollate(object):
    def __call__(self, batch):
        B = len(batch)
        wavs1 = torch.zeros((B, (train_frames + 1) * DOWNSAMPLE_FACTOR), dtype=torch.float32)
        wavs2 = torch.zeros((B, (train_frames + 1) * DOWNSAMPLE_FACTOR), dtype=torch.float32)
        max_starts = [max(item['wav'].shape[-1] - (train_frames + 1) * DOWNSAMPLE_FACTOR, 0)
                      for item in batch]
        starts1 = [random.choice(range(m)) if m > 0 else 0 for m in max_starts]
        starts2 = [random.choice(range(m)) if m > 0 else 0 for m in max_starts]
        spk_labels = []
        feat_lengths = []
        for i, item in enumerate(batch):
            spk = item['speaker_label']
            wav = item['wav']
            if wav.shape[-1] < (train_frames + 1) * DOWNSAMPLE_FACTOR:
                feat_length = wav.shape[-1] // DOWNSAMPLE_FACTOR - 1
            else:
                feat_length = train_frames
            wavs1[i, :(feat_length + 1) * DOWNSAMPLE_FACTOR] = wav[starts1[i]:starts1[i] + (feat_length + 1) * DOWNSAMPLE_FACTOR]
            wavs2[i, :(feat_length + 1) * DOWNSAMPLE_FACTOR] = wav[starts2[i]:starts2[i] + (feat_length + 1) * DOWNSAMPLE_FACTOR]
            feat_lengths.append(feat_length)
            spk_labels.append(spk)
        feat_lengths = torch.LongTensor(feat_lengths)
        spk_labels = torch.LongTensor(spk_labels)
        return {'wavs1': wavs1, 'wavs2': wavs2, 'feature_lengths': feat_lengths, 'speaker_labels': spk_labels}


class FHSTriplet(Dataset):
    def __init__(self, fhs_ds):
        self.ds = fhs_ds
        self.spk2id = {}
        for i, (_, _, wav_paths, _) in enumerate(fhs_ds.wav_list):
            spk = fhs_ds.get_speaker(wav_paths[0])
            if not spk in self.spk2id:
                self.spk2id[spk] = []
            self.spk2id[spk].append(i)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        wav = item['wav']
        feat_len = item['feature_length']
        spk = item['speaker_label']
        label = item['dementia_label']
        idxs = self.spk2id[spk]

        # Sample positive pair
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
        neg_spk = random.choice(sorted(self.spk2id))
        while neg_spk == spk:
            neg_spk = random.choice(sorted(self.spk2id))
        neg_idx = random.choice(self.spk2id[neg_spk])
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


class FHSPreferencePairs(Dataset):
    """
    Creates synthetic preference pairs (winner, loser) using ground-truth labels.
    """
    def __init__(self, fhs_ds, fhs_vc_ds_dict):
        self.ds = fhs_ds
        self.vc_ds_dict = fhs_vc_ds_dict
        self.tgt_spks = sorted(fhs_vc_ds_dict)
        self.sample_rate = fhs_ds.sample_rate

        self.idxs_by_class = [[idx for idx, (_, _, _, lbl) in enumerate(fhs_ds.wav_list) if lbl == i] for i in range(fhs_ds.n_class)]
        self.idxs_by_spk = {}
        for idx, (_, _, wav_paths, _) in enumerate(fhs_ds.wav_list):
            spk = fhs_ds.get_speaker(wav_paths[0])
            if spk not in self.idxs_by_spk:
                self.idxs_by_spk[spk] = []
            self.idxs_by_spk[spk].append(idx)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        spk = self.ds.spks[item['speaker_label']]

        # Sample speaker negatives
        tgt_spks = [tgt_spk for tgt_spk in self.tgt_spks if tgt_spk != spk]
        tgt_spk = random.choice(tgt_spks)
        wav_new_spk = self.vc_ds_dict[tgt_spk][idx]['wav']
        if item['wav'].shape[-1] > wav_new_spk.shape[-1]:
            pad = item['wav'].shape[-1] - wav_new_spk.shape[-1]
            wav_new_spk = F.pad(wav_new_spk, (0, pad))
        elif item['wav'].shape[-1] < wav_new_spk.shape[-1]:
            wav_new_spk = wav_new_spk[...,:item['wav'].shape[-1]]

        item['wav_new_spk'] = wav_new_spk

        return item

    def collate_fn(self, batch):
        B = len(batch)
        # {'wav': wav, 'feature_length': feat_len, 'speaker_label': spk, 'dementia_label': label}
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
            wavs[i, :wav_len] = wav[...,:wav_len]
            wavs_new_spk[i, :wav_len] = wav_new_spk

        feat_lengths = torch.LongTensor(feat_lengths)
        dementia_labels = torch.LongTensor(dementia_labels)
        
        return {'wavs': wavs, 'wavs_new_spk': wavs_new_spk, 'feat_lengths': feat_lengths, 'speaker_labels': spk_labels, 'dementia_labels': dementia_labels}
