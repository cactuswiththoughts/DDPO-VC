# DDPO-VC

**DDPO-VC: Speaker De-Identification via Diffusion Denoising Policy Optimization**

DDPO-VC post-trains a diffusion voice conversion model to reduce source-speaker similarity while preserving speech cues relevant to cognitive assessment. A speaker verifier and a dementia classifier provide the privacy and utility rewards. The paper evaluates the tradeoff on ADReSS and Framingham Heart Study (FHS) Gold 92 using speaker-verification equal error rate (EER), dementia-classification AUC, and UTMOS. [Paper](https://arxiv.org/abs/2606.15313) · [Audio demo](https://cactuswiththoughts.github.io/SpeakerDeID-Demo/)

## Run inference with pretrained weights

The [single-file CLI](inference.py) takes a source WAV and writes a mono 16 kHz WAV. It feeds WavLM layer 18 features directly into the diffusion model and uses a matching HiFi-GAN vocoder. It works without dataset manifests or a reward classifier.

From the repository root, use Python 3.10 or later with matching PyTorch and TorchAudio builds (2.6 or later). On Apple Silicon, use a native ARM Python. The kNN-VC checkout supplies the WavLM implementation. [kNN-VC v0.1](https://github.com/bshall/knn-vc/tree/v0.1)

```bash
python -m pip install -r requirements-inference.txt
git clone --branch v0.1 --depth 1 https://github.com/bshall/knn-vc.git ../knn-vc
export PYTHONPATH="$PWD/../knn-vc${PYTHONPATH:+:$PYTHONPATH}"
```

The default bundle contains the two checkpoints verified together in CPU inference and their vocoder configuration. The download links target the proposed Hugging Face repository `cactuswiththoughts/ddpo-vc` and become usable after upload.

| Bundle path | Release contents | Hugging Face download |
| --- | --- | --- |
| `vc.pt` | Pretrained de-id model on FHS | [Pretrained VC weights](https://drive.google.com/file/d/104O-zwjBkkdQjP6Q4qoRTWHe8sd0RtDv/view?usp=sharing) |
| `ddpo_vc.pt` | ADReSS Whisper-synthetic DDPO-VC checkpoint with WavLM-Large and the diffusion decoder. | [DDPO-VC weights](https://drive.google.com/file/d/1awou2LStuQhe4-9nVlEG4Dblga9Zepoj/view?usp=drive_link) |
| `vocoder/voc_hifigan.pth` | Matching HiFi-GAN checkpoint for 16 kHz, 80-bin Mel-spectrograms with a hop size of 320. | [HiFi-GAN weights](https://drive.google.com/file/d/19uHW2vEZ_03dw7cJ3ycTcDwI1P9XDLCW/view?usp=sharing) |
| `vocoder/config.json` | Configuration included in this source repository. [Local config](vocoder/config.json) | [HiFi-GAN config](https://huggingface.co/cactuswiththoughts/ddpo-vc/resolve/main/vocoder/config.json) |

```bash
python inference.py \
  --input source.wav --output converted.wav \
  --model-dir ./checkpoints
```

The CLI selects CUDA when available and otherwise uses CPU. Use `--device` to select a device explicitly, `--steps` to change the 100-step diffusion sampling, `--segment-seconds` to change the 10-second segment size, and `--seed` to change the default seed of 37.

## Hugging Face checkpoint release

After upload, load the bundle by repository ID. Use a commit SHA for `--revision` to pin the exact files. Hugging Face caches the downloaded weights, and `--local-files-only` reads a cached revision offline. For a private or gated repository, authenticate with `hf auth login` or set `HF_TOKEN` to a token with read access. [Hugging Face Hub downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download)

```bash
python inference.py \
  --input source.wav --output converted.wav \
  --repo-id cactuswiththoughts/ddpo-vc --revision main
```

The FHS base diffusion checkpoint is an optional upload for baseline comparisons or DDPO initialization. Add it as `vc.pt` and select it with `--checkpoint-name vc.pt`. [Optional base weights](https://huggingface.co/cactuswiththoughts/ddpo-vc/resolve/main/vc.pt)

Use `--checkpoint-name`, `--vocoder-config-name`, or `--vocoder-checkpoint-name` when the bundle uses different relative filenames. The weight loader also supports `.safetensors`.

Add a model card named `README.md` alongside the upload files. Record the model variant, training data, weight license, and benchmark results. With write access to the model repository, upload the prepared bundle from the Hub CLI. [Model cards](https://huggingface.co/docs/hub/en/model-cards) · [Uploading to the Hub](https://huggingface.co/docs/huggingface_hub/en/guides/upload)

```bash
hf upload cactuswiththoughts/ddpo-vc ./checkpoints .
```

## Research experiments

The original training and evaluation scripts use a CUDA setup with separate devices for diffusion and auxiliary models. Run them from the repository root with `scripts/` on `PYTHONPATH` so that Python finds the research model and classifier modules. The [Slurm recipes](scripts/) record the original experiments and contain site-specific paths, Conda environments, and references to external baselines or helper scripts.

| Workflow | Entry point | Inputs |
| --- | --- | --- |
| ADReSS post-training | [Fixed Whisper reward](train_dec_adress_ddpo_whisper.py), [trainable reward](train_dec_adress_ddpo_trainable_reward.py), [synthetic preferences](train_dec_adress_ddpo_whisper_synthetic.py) | ADReSS train/test manifests, reference speaker pools, base `vc.pt`, matching HiFi-GAN weights, and the relevant reward classifier. |
| Joint ADReSS and FHS Gold 92 post-training | [Synthetic preferences](train_dec_adress_fhs_gold92_ddpo_whisper_synthetic.py) | A manifest root with `ADReSS/` and `FHS_GOLD/` subdirectories, a base `vc.pt`, matching HiFi-GAN weights, and the joint Whisper reward classifier. |
| Dataset inference and evaluation | [ADReSS](inference_adress.py), [FHS Gold 92](inference_fhs_gold92.py) | Corpus manifests, reference speaker pools, VC checkpoint, matching HiFi-GAN weights, and a compatible evaluation classifier. |

Each split uses a `<split>.tsv` whose first line is the audio root and whose later rows start with paths relative to that root. The corresponding `<split>.label` contains one integer label per row. ADReSS also accepts `<split>.lbl` and reads millisecond segment offsets from filenames in the form `S001_0_4250.wav`. ADReSS preference pairs use matching filenames in per-target manifests at `<target-id>/<split>.tsv`. FHS Gold 92 uses diarized filenames to identify participant segments and sample offsets. See the [ADReSS loader](adress_data.py) and [FHS Gold 92 loader](fhs_gold92_data.py) for the filename conventions.

For FHS Gold 92 evaluation, place the reference WAVs in `target_speaker_wavs/<target-id>/` under the manifest directory. Point `--exp_dir` at the VC checkpoint directory, `--classifier_dir` at the directory containing the Whisper `dementia_classifier.pt`, and `--hifigan_dir` at the directory containing `config.json` and `voc_hifigan.pth`.

```bash
PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" python inference_fhs_gold92.py \
  --manifest_dir /path/to/FHS_GOLD \
  --target_speakers target1,target2 \
  --exp_dir /path/to/experiment --ckpt_name ddpo_vc.pt \
  --classifier_dir /path/to/whisper_classifier \
  --hifigan_dir ./checkpoints/vocoder \
  --split test --out_dir ./results/fhs_gold92
```

FHS Gold 92 evaluation writes original and converted WAVs, with the corresponding dementia and speaker-verification metrics in `orig_results.jsonl` and `results.jsonl`. For partitioned runs, set `--n_parts`, select a zero-based `--part`, and give each partition its own output directory to keep its results together.

The post-training scripts initialize from `<exp_dir>/vc.pt` or resume model weights from `<exp_dir>/ddpo_vc.pt`. They save the current model state dict as `ddpo_vc.pt` and periodic snapshots as `ddpo_vc_step<step>.pt`.

Research scripts also rely on dependencies such as Whisper, SpeechBrain, and scikit-learn. Several historical recipes require project-specific Whisper classifier helpers and feature-vocoder baselines from the original research environment. Obtain the corpus data and experiment checkpoints separately.

## Citation

```bibtex
@misc{wang2026ddpovc,
  title         = {DDPO-VC: Speaker De-Identification via Diffusion Denoising Policy Optimization},
  author        = {Wang, Liming and Karjadi, Cody and Au, Rhoda and Glass, James},
  year          = {2026},
  eprint        = {2606.15313},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2606.15313}
}
```

## License

The code is available under the [MIT License](LICENSE).
