import csv
import json
from collections import defaultdict
from pathlib import Path
import torchaudio
import numpy as np
import torch, torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset
import random
import os
from tqdm import tqdm
from params import seed as random_seed
from params import train_frames
DOWNSAMPLE_FACTOR=320


def make_data_dict(audio_dir, wav_paths, labels, speakers, min_dur=1, max_dur=20):
    '''
    Create a dictionary that maps wav ids to a list of tuples [start, end, [wav_path], label]
    '''
    data_dict = defaultdict(list)
    role_labels = []
    count = 0
    for p, y in zip(wav_paths, labels):
        parts = Path(p).stem.split('_')
        wav_id = '_'.join(parts[:4])

        if parts[1] == parts[4]:
            spk = 'Participant'
        else:
            spk = 'Interviewer'

        if spk in speakers:
            start, end = parts[-2:]
            start = int(start)
            end = int(end)
            if min_dur * 16e3 <= (end - start) <= max_dur * 16e3:
                count += 1
                data_dict[wav_id].append([start, end, [p], y])
                role_labels.append(['Interviewer', 'Participant'].index(spk))
    print(f'Keep {count} of {len(wav_paths)} files between {min_dur} and {max_dur}s')
    return data_dict, role_labels


class FHSGoldDataset(Dataset):
    def __init__(
            self,
            audio_dir='/data/sls/d/corpora/original/FHS/FHS_2022_Gold92/all_audios_16kHz', 
            folder='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92',
            split='all',
            audio_conf={},
            merge_dur=-1,
            n_class=2,
            add_silence=True,
            speakers=['Participant'],
            sample_rate = 16000,
            hop_length = 320,
        ):
        """
        Dataset that manages audio recordings
        :param dataset_json_file
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.multiple = 64 * hop_length  # UNet alignment

        self.split = split
        self.add_silence = add_silence
        self.merge_dur = merge_dur

        spks = []
        with open(f'{folder}/{split}.tsv', 'r') as f_tsv,\
            open(f'{folder}/{split}.label', 'r') as f_lbl:
            lines = f_tsv.read().strip().split('\n')
            root = lines.pop(0)
            wav_paths = [os.path.join(root, l.strip().split('\t')[0]) for l in lines]
            
            lines = f_lbl.read().strip().split('\n')
            labels = list(map(int, lines))
            if n_class == 2:
                labels = list(map(lambda x: int(x > 0), labels))
            self.label_num = len(set(labels))
            self.pos_num = sum(labels)
            self.total_num = len(labels)
            assert(len(labels) == len(wav_paths), "number of wavs and number of labels should match")
            print(f'Number of classes: {self.label_num}')
      
        self.n_class = n_class
        # dataset spectrogram mean and std, used to normalize the input
        print('---------------the {:s} dataloader---------------'.format(split))

        data_dict, self.role_labels = make_data_dict(audio_dir, wav_paths, labels, speakers)
        if merge_dur > 0:
            data_dict = self.merge(data_dict, merge_dur)

        self.wav_list = [x+[id_date] for id_date in data_dict for x in data_dict[id_date]]

    def id2spk(self, id_date):
        spk = id_date.split('_')[-1]
        return spk

    def pad_to_multiple(self, x):
        T = x.shape[-1]
        pad = (self.multiple - T % self.multiple) % self.multiple + DOWNSAMPLE_FACTOR
        return F.pad(x, (0, pad)), pad

    def __getitem__(self, index):
        """
        returns: image, audio, nframes
        where image is a FloatTensor of size (3, H, W)
        audio is a FloatTensor of size (N_freq, N_frames) for spectrogram, or (N_frames) for waveform
        nframes is an integer
        """
        start, end, wav_paths, label, id_date = self.wav_list[index]
        spk = self.id2spk(id_date)
        role_label = self.role_labels[index]

        xs = []
        for wav_path in wav_paths:
            x, sr = torchaudio.load(wav_path)
            if sr != 16000:
                x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=16000)
            xs.append(x)
        wav = torch.cat(xs, dim=-1)
        wav, _ = self.pad_to_multiple(wav)
        if wav.shape[1] < 50:
            print(f'Warning: utterance too short with length {x.shape[1]}')
            wav = torch.zeros(1, 16000)
        size = wav.shape[-1] // DOWNSAMPLE_FACTOR - 1

        onehot_label = F.one_hot(torch.tensor(label), num_classes=self.n_class).float()
        onehot_label[label] = 1.0
        return {'wav': wav, 'feature_length': size, 'label': onehot_label, 'speaker_label': spk, 'dementia_label': label, 'role_label': role_label}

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
#            print('new_flist[:5]:', new_flist[:5])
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
        role_labels = [sample['role_label'] for sample in batch]

        train_frames = max([sample['wav'].shape[-1] for sample in batch])
        wavs = torch.zeros(B, train_frames, dtype=torch.float32)
        for i, wav in enumerate(wav_list):
            wav_len = wav.shape[-1]
            wavs[i, :wav_len] = wav[...,:wav_len]

        feat_lengths = torch.LongTensor(feat_lengths)
        dementia_labels = torch.LongTensor(dementia_labels)
        role_labels = torch.LongTensor(role_labels)

        return {'wavs': wavs, 'feat_lengths': feat_lengths, 'speaker_labels': spk_labels, 'dementia_labels': dementia_labels, 'role_labels': role_labels}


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
            wav = item['wav'].squeeze(0)
            if wav.shape[-1] < (train_frames + 1) * DOWNSAMPLE_FACTOR:
                feat_length = wav.shape[-1] // DOWNSAMPLE_FACTOR - 1
            else:
                feat_length = train_frames
            wavs1[i, :(feat_length + 1) * DOWNSAMPLE_FACTOR] = wav[starts1[i]:starts1[i] + (feat_length + 1) * DOWNSAMPLE_FACTOR]
            wavs2[i, :(feat_length + 1) * DOWNSAMPLE_FACTOR] = wav[starts2[i]:starts2[i] + (feat_length + 1) * DOWNSAMPLE_FACTOR]
            feat_lengths.append(feat_length)
            spk_labels.append(spk)
        feat_lengths = torch.LongTensor(feat_lengths)
        return {'wavs1': wavs1, 'wavs2': wavs2, 'feature_lengths': feat_lengths, 'speaker_labels': spk_labels}


class FHSGoldTriplet(Dataset):
    def __init__(self, fhs_ds):
        self.ds = fhs_ds
        self.spk2id = {}
        for i, (_, _, wav_paths, _, id_date) in enumerate(fhs_ds.wav_list):
            spk = fhs_ds.id2spk(id_date)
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
        while pos_idx == idx:
            pos_idx = random.choice(idxs)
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


