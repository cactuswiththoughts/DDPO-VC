# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

import json
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.io import wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from pathlib import Path
from torch import Tensor

MAX_POOL_DUR = 120
DOWNSAMPLE_FACTOR = 320

global feature_cache
feature_cache = {}
global synthesis_cache
synthesis_cache = {}

def load_checkpoint(checkpoint_path, model, optimizer=None):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location='cpu')
    iteration = checkpoint_dict['iteration']
    learning_rate = checkpoint_dict['learning_rate']
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint_dict['optimizer'])
    saved_state_dict = checkpoint_dict['model']
    if hasattr(model, 'module'):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        try:
            new_state_dict[k] = saved_state_dict[k]
        except:
            print("%s is not in the checkpoint" % k)
            new_state_dict[k] = v
    if hasattr(model, 'module'):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
    print("Loaded checkpoint '{}' (iteration {})".format(
        checkpoint_path, iteration))
    return model, optimizer, learning_rate, iteration


def get_embed_from_npy(tgt_emb_path, spk):
    embs = np.load(tgt_emb_path+'.npy')
    with open(tgt_emb_path+'.tsv', 'r') as f:
        lines = f.read().strip().split('\n')
        _ = lines.pop(0)
        for i, l in enumerate(lines):
            wav_id = Path(l.strip().split('\t')[0]).stem
            if wav_id.split('_')[0] == spk:
                return torch.tensor(embs[i:i+1])
    raise ValueError(f'Speaker {spk} not found')


def save_plot(tensor, savepath):
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(12, 3))
    im = ax.imshow(tensor, aspect="auto", origin="lower", interpolation='none')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.canvas.draw()
    plt.savefig(savepath)
    plt.close()


def save_audio(file_path, sampling_rate, audio):
    audio = np.clip(audio.detach().cpu().squeeze().numpy(), -0.999, 0.999)
    wavfile.write(file_path, sampling_rate, (audio * 32767).astype("int16"))


def path2pools(path: Path, wavlm: nn.Module, match_weights: Tensor, synth_weights: Tensor, device, max_pool_dur=MAX_POOL_DUR):
    """Build pools from a speaker directory or the directory of a speaker WAV."""
    if path.is_dir():
        speaker_dir = path
    elif path.is_file() and path.suffix.lower() == '.wav':
        speaker_dir = path.parent
    else:
        raise FileNotFoundError(f'Expected a target speaker directory or WAV file: {path}')

    wav_paths = sorted(
        wav_path for wav_path in speaker_dir.rglob('*')
        if wav_path.suffix.lower() == '.wav' and wav_path.is_file()
    )
    if not wav_paths:
        raise ValueError(f'No WAV files found in target speaker directory: {speaker_dir}')

    frames_left = int(max_pool_dur * 16000 / DOWNSAMPLE_FACTOR)
    if frames_left < 1:
        raise ValueError('Maximum pool duration must cover at least one WavLM frame')

    matching_pool = []
    synth_pool = []
    for pth in wav_paths:
        if pth in feature_cache and pth in synthesis_cache:
            matching_feats = feature_cache[pth].float() # (seq_len, dim)
            synth_feats = synthesis_cache[pth].float() # (seq_len, dim)
        else:
            feats = get_full_features(pth, wavlm, device)
            matching_feats = ( feats*match_weights[:, None] ).sum(dim=0) # (seq_len, dim)
            synth_feats = ( feats*synth_weights[:, None] ).sum(dim=0) # (seq_len, dim)
            feature_cache[pth] = matching_feats.half().cpu()
            synthesis_cache[pth] = synth_feats.half().cpu()

        matching_pool.append(matching_feats[:frames_left].cpu())
        synth_pool.append(synth_feats[:frames_left].cpu())
        frames_left -= matching_pool[-1].shape[0]
        if frames_left == 0:
            break
    matching_pool = torch.concat(matching_pool, dim=0)
    synth_pool = torch.concat(synth_pool, dim=0)
    return matching_pool, synth_pool # (N, dim)


@torch.inference_mode()
def get_full_features(path, wavlm, device):

    x, sr = torchaudio.load(path)
    x = x.mean(dim=0, keepdim=True)
    if sr != 16000:
        x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=16000)

    # assert sr == 16000
    # This does not work i.t.o the hifigan training.
    # x = F.pad(x, (DOWNSAMPLE_FACTOR//2, DOWNSAMPLE_FACTOR - DOWNSAMPLE_FACTOR//2), value=0)
    # This does.
    n_pad = DOWNSAMPLE_FACTOR - (x.shape[-1] % DOWNSAMPLE_FACTOR)
    x = F.pad(x, (0, n_pad), value=0)

    # extract the representation of each layer
    wav_input_16khz = x.to(device)
    rep, layer_results = wavlm.extract_features(wav_input_16khz, output_layer=wavlm.cfg.encoder_layers, ret_layer_results=True)[0]
    features = torch.cat([x.transpose(0, 1) for x, _ in layer_results], dim=0) # (n_layers, seq_len, dim)

    return features


def get_hparams_from_dir(model_dir):
    config_save_path = os.path.join(model_dir, "config.json")
    with open(config_save_path, "r") as f:
        data = f.read()
    config = json.loads(data)

    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams 


def get_hparams_from_file(config_path):
    with open(config_path, "r") as f:
        data = f.read()
    config = json.loads(data)

    hparams = HParams(**config)
    return hparams 


def load_hifigan(hifigan_dir):
    from hifigan_wavlm.models import Generator
    from hifigan_wavlm.utils import AttrDict

    hfg_dir = Path(hifigan_dir)
    h = json.load(open(hfg_dir / 'config_v1_wavlm.json'))
    h = AttrDict(h)
    g = Generator(h) 
    g.load_state_dict(torch.load(hfg_dir / 'prematch_g_02500000.pt')['generator'])
    g.eval()
    g.remove_weight_norm()
    print(f"[HiFiGAN] Generator loaded with {sum([p.numel() for p in g.parameters()]):,d} parameters.")
    return g, h


class HParams():
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()


def get_mel(wav):
    stft = librosa.core.stft(wav, n_fft=1280, hop_length=320, win_length=1280, window='hann', center=False)
    stftm = np.sqrt(np.real(stft) ** 2 + np.imag(stft) ** 2 + (1e-9))
    mel_spectrogram = np.matmul(mel_basis, stftm)
    log_mel_spectrogram = np.log(np.clip(mel_spectrogram, a_min=1e-5, a_max=None))
    return log_mel_spectrogram 
