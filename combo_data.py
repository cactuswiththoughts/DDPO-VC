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


class ComboDataset(Dataset):
    def __init__(self, dsets):
        self.data = dsets
        self.offsets = []
        offset = 0
        for d in dsets:
            self.offsets.append(offset)
            offset += len(d)

    def __getitem__(self, idx):
        for dset_idx, offset in enumerate(self.offsets):
            if idx < offset + len(self.data[dset_idx]):
                break
        return self.data[dset_idx][idx-offset]

    def __len__(self):
        return sum([len(d) for d in self.data])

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
