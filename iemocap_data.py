from collections import defaultdict
import csv
import json
import logging
import os
import pandas as pd
import random
import numpy as np
import re
import sys
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as T
from torch.utils.data import Dataset
from tqdm import tqdm
from pathlib import Path
from params import seed as random_seed
from params import train_frames
from speechbrain.dataio.dataio import read_audio
LABELS = ['hap', 'neu', 'ang', 'sad']

logging.basicConfig(
    format='%(asctime)s | %(name)s | %(message)s',
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger('IEMOCAP Dataset')
DOWNSAMPLE_FACTOR=320
SAMPLERATE = 16000
NUMBER_UTT = 5531


class IEMOCAP(Dataset):
    def __init__(self, data_dir, split, wav_dir=None, min_sec=1, max_sec=10):
        self.multiple = 64 * DOWNSAMPLE_FACTOR
        data_dir = Path(data_dir)
        json_path = data_dir / f'{split}.json'
        if not json_path.exists():
            prepare_data(
                wav_dir,
                str(data_dir / 'train.json'),
                str(data_dir / 'valid.json'),
                str(data_dir / 'test.json'),
            )
        with open(json_path, 'r') as f:
            self.data_dict = json.load(f)
            self.wav_ids = sorted(self.data_dict)

        self.min_sec = 1
        self.max_sec = 10

    def pad_to_multiple(self, x):
        T = x.shape[-1]
        pad = (self.multiple - T % self.multiple) % self.multiple + DOWNSAMPLE_FACTOR  # Add an additional hop to account for wavLM frame reduction
        return F.pad(x, (0, pad)), pad

    def get_speaker(self, fn):
        return Path(fn).stem.split('_')[0] 

    def __getitem__(self, idx):
        datum = self.data_dict[self.wav_ids[idx]] 
        signal = read_audio(datum['wav'])[None]
        if signal.shape[-1] > self.max_sec * 16e3:
            signal = signal[...,:int(self.max_sec*16e3)]

        assert signal.ndim == 2  # XXX
        wav, pad = self.pad_to_multiple(signal)
        duration = wav.shape[-1]
        feat_len = wav.shape[-1] // DOWNSAMPLE_FACTOR - 1
        lbl = LABELS.index(datum['emo']) 
        spk = self.get_speaker(datum['wav'])  
        return {'wav': wav, 'duration': duration, 'feature_length': feat_len, 'speaker_label': spk, 'emotion_label': lbl}

    def __len__(self):
        return len(self.wav_ids)

    def collate_fn(self, batch):
        B = len(batch)
        # {'wav': wav, 'feature_length': feat_len, 'speaker_label': spk, 'dementia_label': label}
        wav_list = [sample['wav'] for sample in batch]
        train_frames = max([sample['wav'].shape[-1] for sample in batch])

        durs = [sample['duration'] for sample in batch]
        max_dur = max(durs)
        rel_durs = [dur / max_dur for dur in durs]
        feat_lengths = [sample['feature_length'] for sample in batch]
        spk_labels = [sample['speaker_label'] for sample in batch]
        emotion_labels = [sample['emotion_label'] for sample in batch]

        wavs = torch.zeros(B, train_frames, dtype=torch.float32)
        for i, wav in enumerate(wav_list):
            wav_len = wav.shape[-1]
            wavs[i, :wav_len] = wav[...,:wav_len]

        rel_durs = torch.tensor(rel_durs)
        feat_lengths = torch.LongTensor(feat_lengths)
        emotion_labels = torch.LongTensor(emotion_labels)

        return {'wavs': wavs, 'rel_durs': rel_durs, 'feat_lengths': feat_lengths, 'speaker_labels': spk_labels, 'emotion_labels': emotion_labels}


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
            if wav.ndim > 1:
                wav = wav[0]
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


class IEMOCAPTriplet(Dataset):
    def __init__(self, iemocap_ds):
        self.ds = iemocap_ds
        self.idxs_by_spk = {}
        for idx, wav_id in enumerate(self.ds.wav_ids):
            datum = iemocap_ds.data_dict[wav_id]
            spk = iemocap_ds.get_speaker(datum['wav'])
            if spk not in self.idxs_by_spk:
                self.idxs_by_spk[spk] = []
            self.idxs_by_spk[spk].append(idx)
    
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        wav = item['wav']
        dur = item['duration']
        feat_len = item['feature_length']
        spk = item['speaker_label']
        label = item['emotion_label']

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
        label_n = item_n['emotion_label']

        return {
            'wav': wav,
            'duration': dur, 
            'feature_length': feat_len, 
            'speaker_label': spk,
            'emotion_label': label,
            'wav_pos': wav_p,
            'feature_length_pos': feat_len_p,
            'wav_neg': wav_n,
            'feature_length_neg': feat_len_n,
            'speaker_label_neg': spk_n,
            'emotion_label_neg': label_n,
            'triplet_idxs': [idx, pos_idx, neg_idx],
        }

    def collate_fn(self, batch):
        B = len(batch)
        triplet_idxs = [sample['triplet_idxs'] for sample in batch]  
        batch_p = [
            {'wav': sample['wav_pos'],
             'feature_length': sample['feature_length_pos'],
             'speaker_label': sample['speaker_label'],
             'emotion_label': sample['emotion_label']}
            for sample in batch
        ]

        batch_n = [
            {'wav': sample['wav_neg'],
             'feature_length': sample['feature_length_neg'],
             'speaker_label': sample['speaker_label_neg'],
             'emotion_label': sample['emotion_label_neg']}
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
        collated['emotion_labels_neg'] = collated_n['emotion_labels']
        collated['triplet_idxs'] = triplet_idxs

        return collated


def prepare_data(
    data_original,
    save_json_train,
    save_json_valid,
    save_json_test,
    split_ratio=[80, 10, 10],
    different_speakers=False,
    test_spk_id=1,
    seed=12,
):
    """
    Prepares the json files for the IEMOCAP dataset.

    Arguments
    ---------
    data_original : str
        Path to the folder where the original IEMOCAP dataset is stored.
    save_json_train : str
        Path where the train data specification file will be saved.
    save_json_valid : str
        Path where the validation data specification file will be saved.
    save_json_test : str
        Path where the test data specification file will be saved.
    split_ratio : list
        List composed of three integers that sets split ratios for train,
        valid, and test sets, respectively.
        For instance split_ratio=[80, 10, 10] will assign 80% of the sentences
        to training, 10% for validation, and 10% for test.
    different_speakers : bool
        If True, splits data so speakers are NOT shared among splits.
    test_spk_id : int
        Id of speaker used for test set, 10 speakers in total.
        Here a leave-two-speaker strategy is used for the split,
        if one test_spk_id is selected for test, the other spk_id in the same
        session is automatically used for validation.
        To perform a 10-fold cross-validation,
        10 experiments with test_spk_id from 1 to 10 should be done.
    seed : int
        Seed for reproducibility

    Returns
    -------
    None

    Example
    -------
    >>> data_original = '/path/to/iemocap/IEMOCAP_full_release'
    >>> prepare_data(data_original, 'train.json', 'valid.json', 'test.json')
    """
    data_original = data_original + "/Session"
    # setting seeds for reproducible code.
    random.seed(seed)

    # Check if this phase is already done (if so, skip it)
    if skip(save_json_train, save_json_valid, save_json_test):
        logger.info("Preparation completed in previous run, skipping.")
        return

    speaker_dict = transform_data(data_original)

    if sum([len(value) for value in speaker_dict.values()]) != NUMBER_UTT:
        raise ValueError(
            "Error: Number of utterances is not 5531, please check your IEMOCAP folder"
        )

    # List files and create manifest from list
    logger.info(
        f"Creating {save_json_train}, {save_json_valid}, and {save_json_test}"
    )

    if different_speakers:
        data_split = split_different_speakers(speaker_dict, test_spk_id)
    else:
        data_split = split_sets(speaker_dict, split_ratio)

    # Creating json files
    create_json(data_split["train"], save_json_train)
    create_json(data_split["valid"], save_json_valid)
    create_json(data_split["test"], save_json_test)


def create_json(wav_list, json_file):
    """
    Creates the json file given a list of wav information.

    Arguments
    ---------
    wav_list : list of list
        The list of wav information (path, label, gender).
    json_file : str
        The path of the output json file
    """

    json_dict = {}
    for obj in wav_list:
        wav_file = obj[0]
        emo = obj[1]
        # Read the signal (to retrieve duration in seconds)
        signal = read_audio(wav_file)
        duration = signal.shape[0] / SAMPLERATE

        uttid = wav_file.split("/")[-1][:-4]

        # Create entry for this utterance
        json_dict[uttid] = {
            "wav": wav_file,
            "length": duration,
            "emo": emo,
        }

    # Writing the dictionary to the json file
    with open(json_file, mode="w") as json_f:
        json.dump(json_dict, json_f, indent=2)

    logger.info(f"{json_file} successfully created!")


def update_json_wav_root(json_file, wav_root):
    """
    Update the data root of the wav information in the json file.

    Arguments
    ---------
    json_file : str
        The path of the output json file

    data_root : str
        The path of the wav root
    """
    with open(json_file, 'r') as f:
        json_dict = json.load(f)

    for k in json_dict:
        wav_path = os.path.join(wav_root, os.path.basename(json_dict[k]['wav']))
        if not os.path.exists(wav_path):
            wav_path = os.path.join(wav_root, json_dict[k]['wav'].replace('downloads/iemocap/', ''))
            if not os.path.exists(wav_path):
                fn = os.path.basename(wav_path)
                parts = fn.split('_')
                spk = parts[0][:-1] + '--_' + parts[-1][0]
                wav_path = os.path.join(wav_root, spk, fn)
            
            if not os.path.exists(wav_path):
                wav_path = os.path.join(wav_root, os.path.basename(wav_path)+'.wav')

        json_dict[k]['wav'] = wav_path

        # Map exc to hap
        if json_dict[k]['emo'] == 'exc':
            json_dict[k]['emo'] = 'hap'
    
    with open(json_file, 'w') as f:
        json.dump(json_dict, f, indent=2)


def skip(*filenames):
    """
    Detects if the data preparation has been already done.
    If the preparation has been done, we can skip it.

    Arguments
    ---------
    *filenames : tuple
        A list of paths to check for existence.

    Returns
    -------
    bool
        if True, the preparation phase can be skipped.
        if False, it must be done.
    """
    for filename in filenames:
        if not os.path.isfile(filename):
            return False
    return True


def split_different_speakers(speaker_dict, test_spk_id):
    """Constructs train, validation and test sets that do not share common
    speakers. There are two different speakers in each session. Train set is
    constituted of 4 sessions (8 speakers), while validation set and test set
    contain each 1 speaker. If test_spk_id is 1, then speaker 2 is selected
    automatically for validation set, and training set contains other 8 speakers.
    If test_spk_id is 2, then speaker 1 is selected for validation set.

    Arguments
    ---------
    speaker_dict: dict
        a dictionary of speaker id and its corresponding audio information
    test_spk_id: int
        Id of speaker used for test set, 10 speakers in total.
        Session1 contains speaker 1&2, Session2 contains speaker 3&4, ...

    Returns
    -------
    dictionary containing train, valid, and test splits.
    """
    data_split = {k: [] for k in ["train", "valid", "test"]}
    data_split["test"].extend(speaker_dict[str(test_spk_id)])

    # use the speaker in the same session as validation set
    if test_spk_id % 2 == 0:
        valid_spk_num = test_spk_id - 1
    else:
        valid_spk_num = test_spk_id + 1

    data_split["valid"].extend(speaker_dict[str(valid_spk_num)])

    for i in range(1, 11):
        if i != valid_spk_num and i != test_spk_id:
            data_split["train"].extend(speaker_dict[str(i)])

    return data_split


def split_sets(speaker_dict, split_ratio):
    """Randomly splits the wav list into training, validation, and test lists.
    Note that a better approach is to make sure that all the classes have the
    same proportion of samples (e.g, spk01 should have 80% of samples in
    training, 10% validation, 10% test, the same for speaker2 etc.). This
    is the approach followed in some recipes such as the Voxceleb one. For
    simplicity, we here simply split the full list without necessarily
    respecting the split ratio within each class.

    Arguments
    ---------
    speaker_dict : list
        a dictionary of speaker id and its corresponding audio information
    split_ratio : list
        List composed of three integers that sets split ratios for train,
        valid, and test sets, respectively.
        For instance split_ratio=[80, 10, 10] will assign 80% of the sentences
        to training, 10% for validation, and 10% for test.

    Returns
    -------
    dictionary containing train, valid, and test splits.
    """

    wav_list = []
    for key in speaker_dict.keys():
        wav_list.extend(speaker_dict[key])

    # Random shuffle of the list
    random.shuffle(wav_list)
    tot_split = sum(split_ratio)
    tot_snts = len(wav_list)
    data_split = {}
    splits = ["train", "valid"]

    for i, split in enumerate(splits):
        n_snts = int(tot_snts * split_ratio[i] / tot_split)
        data_split[split] = wav_list[0:n_snts]
        del wav_list[0:n_snts]
    data_split["test"] = wav_list

    return data_split


# cspell:ignore ahsn
def transform_data(path_loadSession):
    """
    Create a dictionary that maps speaker id and corresponding wavs

    Arguments
    ---------
    path_loadSession : str
        Path to the folder where the original IEMOCAP dataset is stored.

    Returns
    -------
    speaker_dict : dict
        Map from speaker id to wav.

    Example
    -------
    >>> data_original = '/path/to/iemocap/IEMOCAP_full_release/Session'
    >>> data_transformed = '/path/to/iemocap/IEMOCAP_ahsn_leave-two-speaker-out'
    >>> transform_data(data_original, data_transformed)
    """

    speaker_dict = {str(i + 1): [] for i in range(10)}

    speaker_count = 0
    for k in range(5):
        session = load_session("%s%s" % (path_loadSession, k + 1))
        for idx in range(len(session)):
            if session[idx][2] == "F":
                speaker_dict[str(speaker_count + 1)].append(session[idx])
            else:
                speaker_dict[str(speaker_count + 2)].append(session[idx])
        speaker_count += 2

    return speaker_dict


def load_utterInfo(inputFile):
    """
    Load utterInfo from original IEMOCAP database
    """

    # this regex allow to create a list with:
    # [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]
    # [V, A, D] means [Valence, Arousal, Dominance]
    pattern = re.compile(
        r"[\[]*[0-9]*[.][0-9]*[ -]*[0-9]*[.][0-9]*[\]][\t][a-z0-9_]*[\t][a-z]{3}[\t][\[][0-9]*[.][0-9]*[, ]+[0-9]*[.][0-9]*[, ]+[0-9]*[.][0-9]*[\]]",
        re.IGNORECASE,
    )  # noqa
    with open(inputFile, "r") as myfile:
        data = myfile.read().replace("\n", " ")
    result = pattern.findall(data)
    out = []
    for i in result:
        a = i.replace("[", "")
        b = a.replace(" - ", "\t")
        c = b.replace("]", "")
        x = c.replace(", ", "\t")
        out.append(x.split("\t"))
    return out


def load_session(pathSession):
    """Load wav file from IEMOCAP session
    and keep only the following 4 emotions:
    [neural, happy, sad, anger].

    Arguments
    ---------
        pathSession: str
            Path folder of IEMOCAP session.
    Returns
    -------
        improvisedUtteranceList: list
            List of improvised utterancefor IEMOCAP session.
    """
    pathEmo = pathSession + "/dialog/EmoEvaluation/"
    pathWavFolder = pathSession + "/sentences/wav/"

    improvisedUtteranceList = []
    for emoFile in [
        f
        for f in os.listdir(pathEmo)
        if os.path.isfile(os.path.join(pathEmo, f))
    ]:
        for utterance in load_utterInfo(pathEmo + emoFile):
            if (
                (utterance[3] == "neu")
                or (utterance[3] == "hap")
                or (utterance[3] == "sad")
                or (utterance[3] == "ang")
                or (utterance[3] == "exc")
            ):
                path = (
                    pathWavFolder
                    + utterance[2][:-5]
                    + "/"
                    + utterance[2]
                    + ".wav"
                )

                label = utterance[3]
                if label == "exc":
                    label = "hap"

                if emoFile[7] != "i" and utterance[2][7] == "s":
                    improvisedUtteranceList.append(
                        [path, label, utterance[2][18]]
                    )
                else:
                    improvisedUtteranceList.append(
                        [path, label, utterance[2][15]]
                    )
    return improvisedUtteranceList
