# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

import os
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from pathlib import Path
from params import seed as random_seed
from params import train_frames
DOWNSAMPLE_FACTOR=320


def get_test_speakers():
    test_speakers = ['1401', '2238', '3723', '4014', '5126', 
                     '5322', '587', '6415', '8057', '8534']
    return test_speakers


def get_vctk_unseen_speakers():
    unseen_speakers = ['p252', 'p261', 'p241', 'p238', 'p243',
                       'p294', 'p334', 'p343', 'p360', 'p362']
    return unseen_speakers


def get_vctk_unseen_sentences():
    unseen_sentences = ['001', '002', '003', '004', '005']
    return unseen_sentences

# LibriTTS dataset for training speaker-conditional diffusion-based decoder
class VCDecDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_dir, emb_dir, split):
        self.split = split
        manifest_dir = Path(manifest_dir)
        emb_dir = Path(emb_dir)
        self.spk_embs = np.load(emb_dir / f'{split}.npy')

        with open(manifest_dir / f'{split}.tsv', 'r') as f_tsv:
            lines = f_tsv.read().strip().split('\n')
            root = lines.pop(0)
            self.wav_paths = [os.path.join(root, l.strip().split('\t')[0]) for l in lines]
            self.wav_paths = self.wav_paths
            self.speaker_labels = [os.path.basename(p).split('_')[0] for p in self.wav_paths]
            self.speakers = sorted(set(self.speaker_labels))
            self.n_speaker = len(self.speakers)
            print(f'Number of {split} speakers: {self.n_speaker}')
        
        self.wav_dir = os.path.dirname(self.wav_paths[0])

        random.seed(random_seed)
        random.shuffle(self.speakers)

        self.train_info = list(zip(range(len(self.wav_paths)), self.wav_paths, self.speaker_labels))
        print("Total number of %s wavs is %d." % (split, len(self.train_info)))
        print("Total number of %s speakers is %d." % (split, len(self.speakers)))
        random.seed(random_seed)

    def get_vc_data(self, audio_info):
        i, wav_path, spk_name = audio_info
        x, sr = torchaudio.load(wav_path)
        if sr != 16000:
            x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=16000)
        
        n_pad = DOWNSAMPLE_FACTOR - (x.shape[-1] % DOWNSAMPLE_FACTOR)
        x = F.pad(x, (0, n_pad), value=0)
        size = x.shape[-1] // DOWNSAMPLE_FACTOR - 1

        x = x.squeeze(0)
        embed = torch.from_numpy(self.spk_embs[i])
        spk = self.speakers.index(spk_name)
        return (x, embed, size, spk)

    def __getitem__(self, index):
        wav, embed, feat_len, spk = self.get_vc_data(self.train_info[index])
        item = {'wav': wav, 'c': embed, 'feature_length': feat_len, 'speaker_label': spk}
        return item

    def __len__(self):
        return len(self.train_info)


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
        embed = torch.stack([item['c'] for item in batch], 0)
        return {'wavs1': wavs1, 'wavs2': wavs2, 'feature_lengths': feat_lengths, 'c': embed, 'speaker_labels': spk_labels}
