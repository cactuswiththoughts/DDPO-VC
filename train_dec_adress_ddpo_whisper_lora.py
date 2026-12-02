import argparse
import copy
import functools
import json
import logging
import os
import sys
import random
import numpy as np
from pathlib import Path
from shutil import copyfile
from tqdm import tqdm

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils.hubconf import wavlm_large

import params
from adress_data import ADReSS, ADReSSPreferencePairs
from model.vc import RLDiffVC
from model.utils import MelSpectrogramFixed
from model.classifier import ECAPASpeakerVerifier, WhisperMLPClassifier 
from train_whisper_classifier_adress import train_classifier, compute_dementia_scores
from utils.hubconf import wavlm_large
from utils.utils import save_plot, save_audio, load_checkpoint, path2pools, get_hparams_from_file
from vocoder.hifigan import HiFi
logging.basicConfig(format='%(asctime)s | %(name)s | %(message)s',
                    level=logging.INFO,
                    stream=sys.stdout)
logger = logging.getLogger('adress ddpo')

DOWNSAMPLE_FACTOR=320
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_wavlm = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
device_dc = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')  
logger.info('Running on ' + str(device))


def freeze_gradlogp_estimator(model):
    def freeze_module(m):
        for p in m.parameters():
            p.requires_grad = False

    def unfreeze_module(m):
        for p in m.parameters():
            p.requires_grad = True

    # Freeze input / output adaptors
    freeze_module(model.proj)
    freeze_module(model.final_conv)
    freeze_module(model.final_block)

    # Freeze resnet blocks + down/upsample
    for block in model.downs:
        resnet1, resnet2, attn, down = block
        freeze_module(resnet1)
        freeze_module(resnet2)
        freeze_module(down)

    for block in model.ups:
        resnet1, resnet2, attn, up = block
        freeze_module(resnet1)
        freeze_module(resnet2)
        freeze_module(up)

    freeze_module(model.mid_block1)
    freeze_module(model.mid_block2)

    # Freeze early UNet stages
    n = len(model.downs)
    for i in range(n // 2):
        for m in model.downs[i]:
            freeze_module(m)

    # Unfreeze semantic bottlenecks
    for block in model.downs:
        attn = block[2]
        unfreeze_module(attn)
    
    for block in model.ups:
        attn = block[2]
        unfreeze_module(attn)

    unfreeze_module(model.mid_attn)

    # Unfreeze conditioning + time embedding
    unfreeze_module(model.mlp)
    unfreeze_module(model.cond_block)

    if model.use_ref_t:
        unfreeze_module(model.ref_block)

    # Positional embedding has no params, but safe
    unfreeze_module(model.time_pos_emb)

    print_trainable_params(model)
    return model


def print_trainable_params(model):
    total = 0
    trainable = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    print(f"Trainable params: {trainable / 1e6:.2f}M")
    print(f"Total params:     {total / 1e6:.2f}M")
    print(f"Ratio:            {100 * trainable / total:.2f}%")


def reward_function(mels, feat_lengths, labels, reward_model):
    logits = reward_model(mels.to(device_dc), feat_lengths.to(device_dc)).to(device)
    if logits.ndim == 1:
        logits = logits[:, None]
    probs = torch.cat([1 - logits.sigmoid(), logits.sigmoid()], dim=-1)
    reward = probs[torch.arange(len(labels)), labels]
    return reward


def style_reward_function(wav1, wav2, reward_model):
    reward = reward_model(wav1.to(device_dc), wav2.to(device_dc)).to(device).squeeze()
    return 1 - reward 


def dpo_pairwise_loss(
    model,
    ref_model,
    mel_w, feat_w,
    mel_l, feat_l,
    feat_lengths,
    beta: float = 2000,
):
    """
    Minimal DPO-style loss using diffusion per-sample losses as a proxy for -log p(x).
    Let "score" be negative loss (higher is better):
      s_theta(x) = -L_theta(x)
    DPO uses:
      Δ = (sθ(w)-sθ(l)) - (sref(w)-sref(l))
      loss = -log σ(beta * Δ)

    Returns: scalar loss, plus some logging tensors
    """
    begin_time = time.time() 
    Lw, _, Lw_ref = model.compute_per_sample_loss(mel_w, feat_w, feat_lengths, mel_w, ref_model, ref_device=device_wavlm)
    Ll, _, Ll_ref = model.compute_per_sample_loss(mel_l, feat_l, feat_lengths, mel_l, ref_model, ref_device=device_wavlm)
    Lw = Lw.sum(-1).sum(-1)
    Ll = Ll.sum(-1).sum(-1)
    Lw_ref = Lw_ref.sum(-1).sum(-1)
    Ll_ref = Ll_ref.sum(-1).sum(-1)

    s = (-Lw) - (-Ll)          # = Ll - Lw
    sref = (-Lw_ref) - (-Ll_ref)

    delta = s - sref
    delta = (beta * delta).clamp(-5, 5)         # [B]
    loss = -F.logsigmoid(delta).sum()

    # Useful stats
    win_rate = (delta > 0).float().mean()
    return loss, win_rate, delta.mean().detach()


def train_ddpo(args, model, vocoder, reward_fn, style_reward_fn, train_loader, test_set):
    exp_dir = args.exp_dir

    model_ref = copy.deepcopy(model).eval().to(device_wavlm)
    for p in model_ref.parameters():
        p.requires_grad = False
    
    model.decoder.estimator = freeze_gradlogp_estimator(model.decoder.estimator)
    
    logger.info('Initializing optimizers...')
    trainables = [p for p in model.decoder.parameters() if p.requires_grad]
    trainables += [p for p in model.attention.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params=trainables, lr=args.ddpo_lr)

    model.train()

    step = args.start_step
    reward_baseline = 0.0
    total_policy_loss = 0
    total_dpo_loss = 0
    total_kl_loss = 0
    total_win_rate = 0
    total_style_r_mean = 0
    total_content_r_mean = 0
    res_dict = {'step':[], 'policy_loss':[], 'dpo_loss': [], 'kl_loss': [], 'win_rate': [], 'content_r_mean': [], 'style_r_mean': []}
    all_r_mean = []
    while step < args.ddpo_steps:
        for i, batch in tqdm(enumerate(train_loader), total=len(train_set)//batch_size):
            wav = batch['wavs'].to(device)
            wav_new_spk = batch['wavs_new_spk'].to(device)
            feat_lengths = batch['feat_lengths'].to(device)
            lbl = batch['dementia_labels'].to(device)

            mel = mel_fn(wav)[...,:-1]
            mel_new_spk = mel_fn(wav_new_spk)[...,:-1]

            # 1) On-policy sampling
            if args.ddpo_weight > 0:
                with torch.no_grad():
                    wav0, mel0, feat0 = generate(wav, model, mel_fn, vocoder, n_timesteps=50)
                    wav0_new_spk, mel0_new_spk, feat0_new_spk = generate(wav_new_spk, model, mel_fn, vocoder, n_timesteps=50)

                    content_reward = reward_fn(wav0, feat_lengths, lbl)
                    style_reward = args.style_reward_weight * style_reward_fn(wav0, wav)
                    reward = content_reward + style_reward

                # 2) Advantage normalization
                r_mean = reward.mean().item()
                content_r_mean = content_reward.mean().item()
                style_r_mean = style_reward.mean().item()
                all_r_mean.append(content_r_mean + style_r_mean)
                
                # adv = reward
                adv = reward - reward_baseline
                adv = adv.clamp(-args.adv_clip, args.adv_clip).detach()

                with torch.autocast("cuda", dtype=torch.float16): 
                    # 3) DDPO-style loss at random timestep
                    mse, kl_loss, _ = model.compute_per_sample_loss(mel0, feat0, feat_lengths, mel0, model_ref, ref_device=device_wavlm)
                    assert mse.ndim == 3
                    policy_loss = (adv * mse.sum(-1).sum(-1)).sum()
                    kl_loss = kl_loss.sum()
            else:
                feat0 = model.get_features(wav.to(device_wavlm)).to(device)
                feat0_new_spk = model.get_features(wav_new_spk.to(device_wavlm)).to(device) 
                content_reward = reward_fn(wav, feat_lengths, lbl)
                style_reward = style_reward_fn(wav, wav_new_spk)
                adv = content_reward + style_reward
                mse = torch.tensor(0.0).to(device)
                policy_loss = torch.tensor(0.0).to(device)
                kl_loss = torch.tensor(0.0).to(device)
                content_r_mean = content_reward.mean().item()
                style_r_mean = style_reward.mean().item()

            # DPO loss to further encourage speaker invariance
            with torch.autocast("cuda", dtype=torch.float16):
                dpo_loss, win_rate_spk, delta_mean_spk = dpo_pairwise_loss(
                    model=model,
                    ref_model=model_ref,
                    mel_w=mel_new_spk,
                    feat_w=feat0_new_spk,
                    mel_l=mel,
                    feat_l=feat0,
                    feat_lengths=feat_lengths,
                    beta=args.dpo_beta,
                )
                print('adv, mse, dpo_loss:', adv, mse.sum(-1).sum(-1), dpo_loss)  # XXX
                loss = args.ddpo_weight * policy_loss + dpo_loss + args.beta * kl_loss
                loss = loss / args.accumulation_steps
            
            torch.cuda.reset_peak_memory_stats()
            loss.backward()
            print(torch.cuda.max_memory_allocated() / 1e9, "GB")

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            if (step + 1) % args.accumulation_steps == 0:
                if len(all_r_mean):
                    r_mean = np.asarray(all_r_mean).mean()
                    reward_baseline = (
                        args.reward_ema_beta * reward_baseline
                        + (1 - args.reward_ema_beta) * r_mean
                    )
                    all_r_mean = []
                optimizer.step()
                optimizer.zero_grad()

            # 4) Logging / samples
            with open(f'{exp_dir}/ddpo_train_losses.json', 'w') as f_loss:
                json.dump(res_dict, f_loss, indent=2)

            if step % args.sample_every == 0:
                logger.info(
                    f"[{step:04d}] "
                    f"loss={loss.item()} "
                    f"policy={policy_loss.item()} "
                    f"dpo={dpo_loss.item()} "
                    f"kl={kl_loss.item()} "
                    f"content_reward_mean={content_r_mean} "
                    f"style_reward_mean={style_r_mean} "
                    f"spk_win_rate={win_rate_spk:.4f} "
                    f"delta_mean_spk={delta_mean_spk:+.4f}"
                )

                model.eval()
                logger.info('Inference...\n') 
                with torch.no_grad():
                    # test_idxs = np.random.permutation(len(test_set))[:test_size]
                    test_idxs = [0, 4]
                    logger.info(f'test_idxs: {test_idxs}')
                    for i in test_idxs:
                        item = test_set[i]
                        wav = item['wav'].cuda()
                        feat_length = torch.LongTensor([item['feature_length']]).cuda()
                        begin_time = time.time()
                        feat = model.get_features(wav)
                        mel = mel_fn(wav)[...,:-1]

                        # print(f'wav.shape, wav_new_spk.shape, feat_length: {wav.shape}, {mel.shape}, {feat_length}', flush=True)  # XXX
                        logger.info(f'Takes {time.time() - begin_time}s to load features')

                        begin_time = time.time()
                        _, mel_rec = model(mel, feat, feat_length, mel, feat_length, n_timesteps=100)
                        logger.info(f'Takes {time.time() - begin_time}s to sample using diffusion process')

                        save_plot(mel.squeeze().cpu(), f'{exp_dir}/ddpo_original_{i}.png')
                        audio = vocoder(mel.to(device_wavlm)).cpu().squeeze().clamp(-1, 1)
                        save_audio(f'{exp_dir}/ddpo_original_{i}.wav', sampling_rate, audio)

                        save_plot(mel_rec.squeeze().cpu(), f'{exp_dir}/ddpo_reconstructed_{i}_step{step}.png')
                        audio = vocoder(mel_rec.to(device_wavlm)).cpu().squeeze().clamp(-1, 1)

                        save_audio(f'{exp_dir}/ddpo_reconstructed_{i}_step{step}.wav', sampling_rate, audio)

                logger.info('Saving model...\n')
                ckpt = model.state_dict()
                torch.save(ckpt, f=f"{exp_dir}/ddpo_vc.pt")
                if step % 1000 == 0:
                    torch.save(ckpt, f=f"{exp_dir}/ddpo_vc_step{step}.pt") 
            step += 1
            total_policy_loss += policy_loss.item()
            total_content_r_mean += content_r_mean
            total_style_r_mean += style_r_mean
            total_dpo_loss += dpo_loss.item()
            total_kl_loss += kl_loss.item()
            total_win_rate += win_rate_spk.item()
            res_dict['step'].append(step)
            res_dict['policy_loss'].append(total_policy_loss / step)
            res_dict['dpo_loss'].append(total_dpo_loss / step)
            res_dict['kl_loss'].append(total_kl_loss / step)
            res_dict['content_r_mean'].append(total_content_r_mean / step)
            res_dict['style_r_mean'].append(total_style_r_mean / step)
            res_dict['win_rate'].append(total_win_rate / step)

            if step >= args.ddpo_steps:
                break


def generate(wav, model, mel_fn, vocoder, sampling_rate=16000, segment_sec=30, n_timesteps=100):
    wav_len = wav.shape[-1]
    mel = mel_fn(wav)[...,:-1]
    mel_len = mel.shape[-1]
    seg_len = int(segment_sec * sampling_rate)
    if wav_len % seg_len == 0:
        n_segs = wav_len // seg_len
    else:
        n_segs = wav_len // seg_len + 1

    with torch.no_grad():
        segs_converted = []
        mels_converted = []
        feats = []
        for seg_idx in range(n_segs):
            seg = wav[...,seg_idx*seg_len:(seg_idx+1)*seg_len]
            n_pad = DOWNSAMPLE_FACTOR - (seg.shape[-1] % DOWNSAMPLE_FACTOR)
            seg = F.pad(seg, (0, n_pad), mode="constant", value=0)
            mel = mel_fn(seg)[...,:-1]
            feat_length = mel.shape[-1] * seg.new_ones(mel.shape[0]).long()
            if seg.shape[-1] < 8400:
                segs_converted.append(seg)
                mels_converted.append(mel)
                continue

            feat = model.get_features(seg.to(device_wavlm)).to(device)
            _, mel_converted = model(mel, feat, feat_length, mel, feat_length, n_timesteps=n_timesteps)
            mel_converted = mel_converted.squeeze(0)
            wav_converted = vocoder(mel_converted.to(device_wavlm)).squeeze().to(device)

            segs_converted.append(wav_converted)
            mels_converted.append(mel_converted)
            feats.append(feat)
      
    wav_converted = torch.cat(segs_converted, dim=-1)
    mel_converted = torch.cat(mels_converted, dim=-1)
    feat = torch.cat(feats, dim=-2)
    wav_converted = pad_or_truncate(wav_converted, wav_len)
    mel_converted = pad_or_truncate(mel_converted, mel_len)
    feat = pad_or_truncate(feat.permute(0, 2, 1), mel_len).permute(0, 2, 1)

    return wav_converted, mel_converted, feat


def pad_or_truncate(x, l):
    if x.shape[-1] < l:
        pad = l - x.shape[-1]
        x = F.pad(x, (0, pad), mode='constant', value=0)
    elif x.shape[-1] > l:
        x = x[...,:l]
    return x


parser = argparse.ArgumentParser()
parser.add_argument('--manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs')
parser.add_argument('--vc_manifest_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_knnvc')
parser.add_argument('--hifigan_dir', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/vocoder')
parser.add_argument('--target_speakers')
parser.add_argument('--dpo_target_speakers')
parser.add_argument('--num_all_per_class', type=int, default=400)
parser.add_argument('--exp_dir', default='exp/ddpo_vc_fhs_wavlm_L18')
parser.add_argument('--split', default='test')
parser.add_argument('--n_class', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--reward_ema_beta', type=float, default=0.98)
parser.add_argument('--style_reward_weight', type=float, default=0.0)
parser.add_argument('--adv_clip', type=float, default=0.5)
parser.add_argument('--ddpo_lr', type=float, default=2e-5)
parser.add_argument('--ddpo_steps', type=int, default=1000000)
parser.add_argument('--ddpo_weight', type=float, default=0.1)
parser.add_argument('--beta', type=float, default=0.2)
parser.add_argument('--dpo_beta', type=float, default=1)
parser.add_argument('--start_step', type=int, default=0)
parser.add_argument('--sample_every', type=int, default=100)
parser.add_argument('--accumulation_steps', type=int, default=16)
args = parser.parse_args()
print(args)
manifest_dir = Path(args.manifest_dir)
vc_manifest_dir = Path(args.vc_manifest_dir)
hifigan_dir = args.hifigan_dir
exp_dir = args.exp_dir
n_class = args.n_class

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

batch_size = args.batch_size
save_every = 1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info('Running on ' + str(device))

SYNTH_WEIGHTINGS = F.one_hot(torch.tensor(synthesis_layer), num_classes=25).float().to(device)[:, None]
MATCH_WEIGHTINGS = F.one_hot(torch.tensor(matching_layer), num_classes=25).float().to(device)[:, None]

logger.info(f"Matching weightings: {MATCH_WEIGHTINGS.squeeze()}\nSynthesis weightings: {SYNTH_WEIGHTINGS.squeeze()}")

torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

os.makedirs(exp_dir, exist_ok=True)

print('Initializing data loaders...', flush=True)
tgt_wav_dir = manifest_dir
raw_train_set = ADReSS(str(manifest_dir), 'train', tgt_spks=args.dpo_target_speakers.split(','), max_sec=40)
test_set = ADReSS(str(manifest_dir), 'test', tgt_spks=args.dpo_target_speakers.split(','), max_sec=40)
train_set = ADReSSPreferencePairs(raw_train_set)
train_loader = DataLoader(train_set, batch_size=args.batch_size,
                          collate_fn=train_set.collate_fn, num_workers=4, drop_last=True, shuffle=True)
tgt_spks = args.target_speakers.split(',')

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

logger.info('Loading wavlm')
begin_time = time.time()
wavlm = wavlm_large(pretrained=True, progress=True, device=device)
logger.info(f'Finish loading wavlm in {time.time()-begin_time}s')

logger.info('Loading target speaker pools...')
begin_time = time.time()
match_sets = []
for tgt_spk in tgt_spks:
    match_pool, synth_pool = path2pools(
        tgt_wav_dir / tgt_spk, wavlm, MATCH_WEIGHTINGS, SYNTH_WEIGHTINGS, device,
    )
    match_sets.append(match_pool)
logger.info(f'Finish loading target speaker pools in {time.time()-begin_time}s')

logger.info('Initializing and loading models...')
begin_time = time.time()
model = RLDiffVC(
           wavlm, match_sets, 
           n_mels, spk_dim, use_ref_t, dec_dim, 
           beta_min, beta_max, device=device,
           speaker_information_layer=matching_layer,
           device_wavlm=device_wavlm, use_knn=False,
        ).to(device)

if (Path(exp_dir) / 'ddpo_vc.pt').exists():
    model.load_state_dict(torch.load(f'{exp_dir}/ddpo_vc.pt'))
    print(f'Loaded checkpoint from {exp_dir}/ddpo_vc.pt')
elif (Path(exp_dir) / 'vc.pt').exists():
    model.load_state_dict(torch.load(f'{exp_dir}/vc.pt'))
    print(f'Loaded checkpoint from {exp_dir}/vc.pt')
else:
    raise ValueError(f'DDPO training assumes {Path(exp_dir) / "vc.pt"} exists')

logger.info(f'Finish initializing and loading models in {time.time()-begin_time}s')

# logger.info('Decoder:')
# logger.info(model.decoder)

model.wavlm = model.wavlm.to(device_wavlm)

model.eval()

hps = get_hparams_from_file(str(Path(hifigan_dir) / 'config.json'))
vocoder = HiFi(hps.data.n_mel_channels, hps.train.segment_size // hps.data.hop_length, **hps.model).to(device_wavlm)
vocoder.load_state_dict(torch.load(str(Path(hifigan_dir) / 'voc_hifigan.pth'))['model'])
vocoder.eval().dec.remove_weight_norm()

# Load dementia classifier
if (Path(exp_dir) / 'dementia_classifier.pt').exists():
    dementia_model = WhisperMLPClassifier('small', device=device_dc).to(device_dc)
    dementia_model.load_state_dict(torch.load(str(Path(exp_dir) / 'dementia_classifier.pt'))) 
else:
    dementia_model = train_classifier(args)
    dementia_model = dementia_model.to(device_dc)
    dementia_model = dementia_model.whisper.model.to(device_dc)

# Load ECAPA-TDNN speaker verifier
speaker_model = ECAPASpeakerVerifier(device_dc)

reward_fn = functools.partial(
    reward_function, reward_model=dementia_model,
)
style_reward_fn = functools.partial(
    style_reward_function, reward_model=speaker_model,
)

logger.info('Start training.')
torch.backends.cudnn.benchmark = True

train_ddpo(args, model, vocoder, reward_fn, style_reward_fn, train_loader, test_set)
