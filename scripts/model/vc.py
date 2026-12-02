# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

from pathlib import Path

import torch
import torchaudio
from torch import Tensor
from torch.nn import functional as F
from torchaudio import transforms as T

from .base import BaseModule
from .diffusion import Diffusion
from .modules import MLPAttention
from .utils import sequence_mask, fix_len_compatibility, mse_loss, generate_matrix_from_index

# SPEAKER_INFORMATION_LAYER = 6
SPEAKER_INFORMATION_LAYER=18
SPEAKER_INFORMATION_WEIGHTS = generate_matrix_from_index(SPEAKER_INFORMATION_LAYER)


def fast_cosine_dist(source_feats: Tensor, matching_pool: Tensor, device: str = 'cpu') -> Tensor:
    """ Like torch.cdist, but fixed dim=-1 and for cosine distance."""
    source_norms = torch.norm(source_feats, p=2, dim=-1).to(device)
    matching_norms = torch.norm(matching_pool, p=2, dim=-1)
    dotprod = -torch.cdist(source_feats[None].to(device), matching_pool[None], p=2)[0]**2 + source_norms[:, None]**2 + matching_norms[None]**2
    dotprod /= 2

    dists = 1 - ( dotprod / (source_norms[:, None] * matching_norms[None]) )
    return dists


class RLDiffVC(BaseModule):
    def __init__(self, wavlm, match_sets, n_mels, 
                 spk_dim, use_ref_t, dec_dim, beta_min, beta_max, device,
                 speaker_information_layer, device_wavlm=None, use_knn=True):
        super(RLDiffVC, self).__init__()
        self.device = device
        self.device_wavlm = device
        if device_wavlm is not None:
            self.device_wavlm = device_wavlm
        self.n_mels = n_mels
        self.spk_dim = spk_dim
        self.use_ref_t = use_ref_t
        self.dec_dim = dec_dim
        self.beta_min = beta_min
        self.beta_max = beta_max
        # set which features to extract from wavlm
        self.speaker_information_layer = speaker_information_layer
        print(f'Content encoder layer: {self.speaker_information_layer}')
        speaker_information_weights = generate_matrix_from_index(speaker_information_layer)
        self.weighting = torch.tensor(
            speaker_information_weights, device=device
        )[:, None]
        
        # store wavlm
        self.wavlm = wavlm.eval()
        self.match_sets = match_sets
        if match_sets is not None:
            wavlm_dim = match_sets[0].shape[-1]
        
        self.attention = MLPAttention(1024, 1024)
        self.decoder = Diffusion(n_mels, dec_dim, spk_dim, use_ref_t, 
                                 beta_min, beta_max)
        self.sr = 16e3
        self.hop_length = 320
        self.use_knn = use_knn

    def relocate_input(self, x: list):
        device = self.device
        for i in range(len(x)):
            if isinstance(x[i], torch.Tensor) and x[i].device != device:
                x[i] = x[i].to(device)
        return x

    def get_matching_set(self, wavs: list[Path] | list[Tensor], weights=None, vad_trigger_level=7) -> Tensor:
        """ Get concatenated wavlm features for the matching set using all waveforms in `wavs`, 
        specified as either a list of paths or list of loaded waveform tensors of 
        shape (channels, T), assumed to be of 16kHz sample rate.
        Optionally specify custom WavLM feature weighting with `weights`.
        """
        feats = []
        for p in wavs:
            feats.append(self.get_features(p, weights=self.weighting if weights is None else weights, vad_trigger_level=vad_trigger_level))
        
        feats = torch.concat(feats, dim=0).cpu()
        return feats
 
    @torch.inference_mode()
    def get_features(self, path, weights=None, vad_trigger_level=0, x=None):
        """Returns features of `path` waveform as a tensor of shape (seq_len, dim), optionally perform VAD trimming
        on start/end with `vad_trigger_level`.
        """
        # load audio
        if weights == None: weights = self.weighting
        if type(path) in [str, Path]:
            x, sr = torchaudio.load(path, normalize=True)
        else:
            x: Tensor = path
            sr = self.sr
            if x.dim() == 1: x = x[None]
                
        if not sr == self.sr :
            print(f"resample {sr} to {self.sr} in {path}")
            x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
            sr = self.sr
            
        # trim silence from front and back
        if vad_trigger_level > 1e-3:
            transform = T.Vad(sample_rate=sr, trigger_level=vad_trigger_level)
            x_front_trim = transform(x)
            # original way, disabled because it lacks windows support
            #waveform_reversed, sr = apply_effects_tensor(x_front_trim, sr, [["reverse"]])
            waveform_reversed = torch.flip(x_front_trim, (-1,))
            waveform_reversed_front_trim = transform(waveform_reversed)
            waveform_end_trim = torch.flip(waveform_reversed_front_trim, (-1,))
            #waveform_end_trim, sr = apply_effects_tensor(
            #    waveform_reversed_front_trim, sr, [["reverse"]]
            #)
            x = waveform_end_trim

        # extract the representation of each layer
        wav_input_16khz = x.to(self.device_wavlm)
        if torch.allclose(weights, self.weighting):
            # use fastpath
            features = self.wavlm.extract_features(wav_input_16khz, output_layer=self.speaker_information_layer, ret_layer_results=False)[0]
            features = features.squeeze(0)
        else:
            # use slower weighted
            rep, layer_results = self.wavlm.extract_features(wav_input_16khz, output_layer=self.wavlm.cfg.encoder_layers, ret_layer_results=True)[0]
            features = torch.cat([x.transpose(0, 1) for x, _ in layer_results], dim=0) # (n_layers, seq_len, dim)
            # save full sequence
            features = ( features*weights[:, None] ).sum(dim=0) # (seq_len, dim)
       
        if features.ndim == 2:
            features = features[None] 
        return features

    @torch.inference_mode()
    def match(self, query_seq: Tensor, matching_sets: list[Tensor], synth_sets: list[Tensor] = None, 
              topk: int = 4, tgt_loudness_db: float | None = -16,
              target_duration: float | None = None,
              device: str | None = None,
              return_type: str = 'wav') -> Tensor:
        """ Given `query_seq`, `matching_set`, and `synth_set` tensors of shape (N, dim), perform kNN regression matching
        with k=`topk`. Inputs:
            - `query_seq`: Tensor (N1, dim) of the input/source query features.
            - `matching_set`: Tensor (N2, dim) of the matching set used as the 'training set' for the kNN algorithm.
            - `synth_set`: optional Tensor (N2, dim) corresponding to the matching set. We use the matching set to assign each query
                vector to a vector in the matching set, and then use the corresponding vector from the synth set during HiFiGAN synthesis.
                By default, and for best performance, this should be identical to the matching set. 
            - `topk`: k in the kNN -- the number of nearest neighbors to average over.
            - `tgt_loudness_db`: float db used to normalize the output volume. Set to None to disable. 
            - `target_duration`: if set to a float, interpolate resulting waveform duration to be equal to this value in seconds.
            - `device`: if None, uses default device at initialization. Otherwise uses specified device
        Returns:
            - converted waveform of shape (T,)
        """
        device = torch.device(device) if device is not None else self.device
        if synth_sets is None: synth_sets = [matching_set.to(device) for matching_set in matching_sets]
        else: synth_sets = [synth_set.to(device) for synth_set in synth_sets]

        matching_sets = [matching_set.to(device) for matching_set in matching_sets]
        query_seq = query_seq.to(device)

        if target_duration is not None:
            target_samples = int(target_duration*self.sr)
            scale_factor = (target_samples/self.hop_length) / query_seq.shape[0] # n_targ_feats / n_input_feats
            query_seq = F.interpolate(query_seq.T[None], scale_factor=scale_factor, mode='linear')[0].T

        out_feats = []
        for matching_set, synth_set in zip(matching_sets, synth_sets):
            dists = fast_cosine_dist(query_seq, matching_set, device=device)
            best = dists.topk(k=topk, largest=False, dim=-1)
            out_feat = synth_set[best.indices].mean(dim=1)
            out_feats.append(out_feat)
        out_feats = torch.stack(out_feats, dim=-2)
        return out_feats
        

    @torch.no_grad()
    def forward(self, x, wavlm_x, x_lengths, x_ref, x_ref_lengths, n_timesteps,
                mode='ml'):
        """
        Generates mel-spectrogram from source mel-spectrogram conditioned on
        target speaker embedding. Returns:
            1. 'average voice' encoder outputs
            2. decoder outputs
        
        Args:
            x (torch.Tensor): batch of source mel-spectrograms.
            wavlm_x (torch.Tensor): batch of source WavLM features.
            x_lengths (torch.Tensor): numbers of frames in source mel-spectrograms.
            x_ref (torch.Tensor): batch of reference mel-spectrograms.
            x_ref_lengths (torch.Tensor): numbers of frames in reference mel-spectrograms.
            c (torch.Tensor): batch of reference speaker embeddings
            n_timesteps (int): number of steps to use for reverse diffusion in decoder.
            mode (string, optional): sampling method. Can be one of:
              'pf' - probability flow sampling (Euler scheme for ODE)
              'em' - Euler-Maruyama SDE solver
              'ml' - Maximum Likelihood SDE solver
        """
        x, x_lengths = self.relocate_input([x, x_lengths])
        x_ref, x_ref_lengths = self.relocate_input([x_ref, x_ref_lengths])
        b, _, n_feats = wavlm_x.shape
        max_length = int(x_lengths.max())
        max_length_new = fix_len_compatibility(max_length)
        c = x.new_zeros(b, 192) 

        x_mask = sequence_mask(x_lengths).unsqueeze(1).to(x.dtype)
        x_ref_mask = sequence_mask(x_ref_lengths).unsqueeze(1).to(x_ref.dtype)
        
        if self.use_knn:
            matched_wavlm_x = self.match(wavlm_x.reshape(-1, n_feats), self.match_sets, return_type='feat')
            matched_wavlm_x = matched_wavlm_x.reshape(-1, max_length, len(self.match_sets), n_feats)
            mean_wavlm_x = self.attention(matched_wavlm_x.clone().mean(1, keepdim=True), matched_wavlm_x.clone())
        else:
            mean_wavlm_x = wavlm_x

        mean_wavlm_x = mean_wavlm_x.permute(0, 2, 1)
        mean_x = self.decoder.compute_diffused_mean(x, x_mask, torch.zeros_like(x), 1.0)

        x_mask_new = sequence_mask(x_lengths, max_length_new).unsqueeze(1).to(x.dtype)
        
        mean_x_new = torch.zeros((b, self.n_mels, max_length_new), dtype=x.dtype,
                                 device=x.device)
        mean_wavlm_x_new = torch.zeros((b, n_feats, max_length_new), dtype=x.dtype,
                                 device=x.device)

        for i in range(b):
            mean_x_new[i, :, :x_lengths[i]] = mean_x[i, :, :x_lengths[i]]
            mean_wavlm_x_new[i, :, :x_lengths[i]] = mean_wavlm_x[i, :, :x_lengths[i]]

        z = mean_x_new
        z += torch.randn_like(mean_x_new, device=mean_x_new.device)

        y = self.decoder(z, x_mask_new, mean_wavlm_x_new, x_ref, x_ref_mask, c,
                         n_timesteps, mode)

        return mean_x, y[:, :, :max_length]
    
    def compute_loss(self, x, wavlm_x, x_lengths, x_ref):
        """
        Computes diffusion (score matching) loss.
            
        Args:
            x (torch.Tensor): batch of source speech features.
            x_lengths (torch.Tensor): numbers of frames in source speech features.
            x_ref (torch.Tensor): batch of reference speech features.
            c (torch.Tensor): batch of reference speaker embeddings
        """
        x, x_lengths, x_ref = self.relocate_input([x, x_lengths, x_ref])
        b, max_len, n_feats = wavlm_x.shape
        x_mask = sequence_mask(x_lengths, max_length=max_len).unsqueeze(1).to(x.dtype)

        # max_len = int(x_lengths.max())
        c = x.new_zeros(b, 192)
        
        if self.use_knn:
            matched_wavlm_x = self.match(wavlm_x.reshape(-1, n_feats), self.match_sets, self.match_sets)
            matched_wavlm_x = matched_wavlm_x.reshape(-1, max_len, len(self.match_sets), n_feats)
#           mean_wavlm_x = self.attention(matched_wavlm_x.clone().mean(1, keepdim=True), matched_wavlm_x.clone())
            mean_wavlm_x = matched_wavlm_x.mean(-2)
        else:
            mean_wavlm_x = wavlm_x

        diff_loss = self.decoder.compute_loss(x, x_mask, mean_wavlm_x.permute(0, 2, 1), x_ref, c)
        return diff_loss, mean_wavlm_x

    def compute_per_sample_loss(self, x, wavlm_x, x_lengths, x_ref, ref_model, ref_device=None):
        x, x_lengths, x_ref = self.relocate_input([x, x_lengths, x_ref])
        x_mask = sequence_mask(x_lengths).unsqueeze(1).to(x.dtype)
        b, _, n_feats = wavlm_x.shape
        max_len = int(x_lengths.max())
        c = x.new_zeros(b, 192)

        if self.use_knn:
            matched_wavlm_x = self.match(wavlm_x.reshape(-1, n_feats), self.match_sets, self.match_sets)
            matched_wavlm_x = matched_wavlm_x.reshape(-1, max_len, len(self.match_sets), n_feats)
            mean_wavlm_x = matched_wavlm_x.mean(-2)
        else:
            mean_wavlm_x = wavlm_x

        if ref_device is None:
            ref_device = x.device
        diff_loss, kl_loss, ref_diff_loss = self.decoder.compute_per_sample_loss(x, x_mask, mean_wavlm_x.permute(0, 2, 1), x_ref, c, ref_model=ref_model.decoder, ref_device=ref_device)
        return diff_loss, kl_loss, ref_diff_loss


# the diffusion-based speaker-conditional decoder
class DiffVC(BaseModule):
    def __init__(self, wavlm, n_mels, spk_dim, use_ref_t, 
                dec_dim, beta_min, beta_max, device): 
        super(DiffVC, self).__init__()
        self.device = device
        self.n_mels = n_mels
        self.spk_dim = spk_dim
        self.use_ref_t = use_ref_t
        self.dec_dim = dec_dim
        self.beta_min = beta_min
        self.beta_max = beta_max
        # set which features to extract from wavlm
        self.weighting = torch.tensor(SPEAKER_INFORMATION_WEIGHTS, device=device)[:, None]
        self.wavlm = wavlm.eval()
        self.decoder = Diffusion(n_mels, dec_dim, spk_dim, use_ref_t, 
                                 beta_min, beta_max)
        self.sr = 16e3

    @torch.inference_mode()
    def get_features(self, path, weights=None, vad_trigger_level=0, x=None):
        """Returns features of `path` waveform as a tensor of shape (seq_len, dim), optionally perform VAD trimming
        on start/end with `vad_trigger_level`.
        """
        # load audio
        if weights == None: weights = self.weighting
        if type(path) in [str, Path]:
            x, sr = torchaudio.load(path, normalize=True)
        else:
            x: Tensor = path
            sr = self.sr
            if x.dim() == 1: x = x[None]
                
        if not sr == self.sr :
            print(f"resample {sr} to {self.sr} in {path}")
            x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
            sr = self.sr
            
        # trim silence from front and back
        if vad_trigger_level > 1e-3:
            transform = T.Vad(sample_rate=sr, trigger_level=vad_trigger_level)
            x_front_trim = transform(x)
            # original way, disabled because it lacks windows support
            #waveform_reversed, sr = apply_effects_tensor(x_front_trim, sr, [["reverse"]])
            waveform_reversed = torch.flip(x_front_trim, (-1,))
            waveform_reversed_front_trim = transform(waveform_reversed)
            waveform_end_trim = torch.flip(waveform_reversed_front_trim, (-1,))
            #waveform_end_trim, sr = apply_effects_tensor(
            #    waveform_reversed_front_trim, sr, [["reverse"]]
            #)
