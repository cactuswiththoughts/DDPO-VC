"""Run DDPO-VC on one recording with a local or Hugging Face model bundle."""

import argparse
import json
import math
import pickle
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import params


def checkpoint_paths(args):
    names = []
    for name in (args.checkpoint_name, args.vocoder_config_name, args.vocoder_checkpoint_name):
        path = PurePosixPath(name)
        if path.is_absolute() or not path.parts or ".." in path.parts or any(c in name for c in "\\:*?[]"):
            raise ValueError(f"Expected a relative checkpoint bundle filename, got {name!r}")
        names.append(path.as_posix())

    if args.model_dir is not None:
        directory = args.model_dir
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        try:
            directory = Path(snapshot_download(
                repo_id=args.repo_id,
                revision=args.revision,
                allow_patterns=names,
                local_files_only=args.local_files_only,
            ))
        except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
            raise ValueError(f"Could not resolve Hugging Face bundle {args.repo_id}: {exc}") from exc

    paths = tuple(directory / name for name in names)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint bundle files: " + ", ".join(missing))
    return paths


def load_weights(path):
    import torch

    if path.suffix.lower() == ".safetensors":
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        try:
            return load_file(str(path), device="cpu")
        except SafetensorError as exc:
            raise ValueError(f"Could not load weights from {path}: {exc}") from exc

    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    except (EOFError, IndexError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError(f"Could not load weights from {path}: {exc}") from exc

    if isinstance(state, Mapping):
        for key in ("state_dict", "model"):
            if isinstance(state.get(key), Mapping):
                return state[key]
        return state
    raise ValueError(f"Expected a model state dict in {path}")


def load_model(path, device):
    try:
        from wavlm.WavLM import WavLM, WavLMConfig
    except ModuleNotFoundError as exc:
        if exc.name not in ("wavlm", "wavlm.WavLM"):
            raise
        raise ValueError("Add the kNN-VC v0.1 checkout to PYTHONPATH for WavLM (see README.md)") from exc

    from scripts.model.vc import RLDiffVC

    # Architecture of the original WavLM-Large weights embedded in the VC checkpoint.
    encoder_config = WavLMConfig({
        "extractor_mode": "layer_norm",
        "encoder_layers": 24,
        "encoder_embed_dim": 1024,
        "encoder_ffn_embed_dim": 4096,
        "encoder_attention_heads": 16,
        "layer_norm_first": True,
        "normalize": True,
        "relative_position_embedding": True,
        "num_buckets": 320,
        "max_distance": 800,
        "gru_rel_pos": True,
    })
    model = RLDiffVC(
        WavLM(encoder_config), None, params.n_mels, params.spk_dim, params.use_ref_t,
        params.dec_dim, params.beta_min, params.beta_max, device=device,
        speaker_information_layer=params.matching_layer, use_knn=False,
    )
    try:
        model.load_state_dict(load_weights(path), assign=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible full DDPO-VC checkpoint {path}: {exc}") from exc
    return model.eval().to(device)


def load_vocoder(config_path, checkpoint, device):
    from vocoder.hifigan import HiFi

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        data = config["data"]
        expected = {
            "sampling_rate": params.sampling_rate,
            "n_mel_channels": params.n_mels,
            "hop_length": params.hop_size,
            "filter_length": params.n_fft,
            "win_length": params.n_fft,
            "mel_fmin": 0,
            "mel_fmax": params.f_max,
        }
        for key, value in expected.items():
            if data[key] != value:
                raise ValueError(f"expected {key}={value}, found {data[key]}")
        if math.prod(config["model"]["upsample_rates"]) != params.hop_size:
            raise ValueError("vocoder upsampling must match the mel hop size")
        vocoder = HiFi(
            params.n_mels, config["train"]["segment_size"] // params.hop_size, **config["model"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid HiFi-GAN configuration {config_path}: {exc}") from exc

    try:
        vocoder.load_state_dict(load_weights(checkpoint))
    except RuntimeError as exc:
        raise ValueError(f"Incompatible HiFi-GAN checkpoint {checkpoint}: {exc}") from exc
    vocoder.eval().dec.remove_weight_norm()
    return vocoder.to(device)


def convert(args):
    import soundfile
    import torch
    from torch.nn import functional as F
    from torchaudio.functional import resample

    from scripts.model.utils import MelSpectrogramFixed

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose auto, cpu, or a CUDA device such as cuda:1")
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device} is unavailable")

    waveform, sample_rate = soundfile.read(args.input, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(waveform).mean(dim=1, keepdim=True).T
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f"Expected non-empty, finite audio in {args.input}")
    if sample_rate != params.sampling_rate:
        waveform = resample(waveform, sample_rate, params.sampling_rate)

    torch.manual_seed(args.seed)
    model_path, config_path, vocoder_path = checkpoint_paths(args)
    model = load_model(model_path, device)
    vocoder = load_vocoder(config_path, vocoder_path, device)
    mel_spectrogram = MelSpectrogramFixed(
        sample_rate=params.sampling_rate, n_fft=params.n_fft, win_length=params.n_fft,
        hop_length=params.hop_size, f_min=0, f_max=params.f_max, n_mels=params.n_mels,
    ).to(device)

    duration = waveform.shape[-1] / params.sampling_rate
    segment_samples = round(min(args.segment_seconds, duration) * params.sampling_rate)
    hop = params.hop_size
    converted_segments = []
    with torch.inference_mode():
        for segment in waveform.split(segment_samples, dim=-1):
            num_samples = segment.shape[-1]
            frames = max(4, (num_samples + hop - 1) // hop)
            # WavLM's 400-sample receptive field needs 80 samples beyond a 320-sample hop.
            padded = F.pad(segment.to(device), (0, frames * hop + 80 - num_samples))
            mel = mel_spectrogram(padded)
            features = model.get_features(padded)
            if features.shape[1] != mel.shape[-1]:
                raise RuntimeError("WavLM and the mel spectrogram produced different frame counts")
            lengths = torch.tensor([mel.shape[-1]], device=device)
            _, converted_mel = model(mel, features, lengths, mel, lengths, n_timesteps=args.steps)
            audio = vocoder(converted_mel).reshape(-1)
            if audio.numel() < num_samples or not torch.isfinite(audio).all():
                raise RuntimeError("HiFi-GAN returned invalid audio")
            converted_segments.append(audio[:num_samples].cpu())

    output = torch.cat(converted_segments).clamp(-1, 1).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(args.output, output, params.sampling_rate, format="WAV", subtype="PCM_16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source audio file")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path, help="Local directory with pretrained checkpoints")
    source.add_argument("--repo-id", help="Hugging Face model repository, e.g. organization/ddpo-vc")
    parser.add_argument("--revision", help="Hugging Face commit, tag, or branch")
    parser.add_argument("--local-files-only", action="store_true", help="Read the Hugging Face cache offline")
    parser.add_argument("--checkpoint-name", default="ddpo_vc.pt", help="Full DDPO-VC state dict in the bundle")
    parser.add_argument("--vocoder-config-name", default="vocoder/config.json")
    parser.add_argument("--vocoder-checkpoint-name", default="vocoder/voc_hifigan.pth")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:1")
    parser.add_argument("--steps", type=int, default=100, help="Diffusion denoising steps (default: 100)")
    parser.add_argument("--segment-seconds", type=float, default=10.0, help="Chunk duration (default: 10)")
    parser.add_argument("--seed", type=int, default=params.seed, help="PyTorch random seed (default: %(default)s)")
    args = parser.parse_args()

    if args.model_dir is not None and (args.revision or args.local_files_only):
        parser.error("--revision and --local-files-only require --repo-id")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not math.isfinite(args.segment_seconds) or args.segment_seconds < 0.02:
        parser.error("--segment-seconds must be at least 0.02")
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the input path")

    try:
        convert(args)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"{exc}. Install the dependencies in requirements-inference.txt.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
