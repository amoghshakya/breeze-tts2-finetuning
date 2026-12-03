# Instavar Breeze TTS 2 fine-tuning

An independent, source-only companion for LoRA and full supervised fine-tuning
of [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts).

This repository adds the training and evaluation surface that is not included in
the upstream inference release. It does not contain model weights, adapters,
checkpoints, training audio, or generated speech.

Instavar is not affiliated with or endorsed by BreezeBlue or RESONIA, INC.

## Published research derivatives

- [Instavar SG Narration LoRA R8](https://huggingface.co/instavar/sg-narration-lora-r8)
- [Instavar SG Narration Full SFT](https://huggingface.co/instavar/sg-narration-full-sft)
- [Breeze TTS 2 fine-tuning collection](https://huggingface.co/collections/instavar/breeze-tts-2-fine-tuning-by-instavar-6a9a9a9d15c0cacc893b3c55)
- [Matched LoRA and full-SFT experiment report](https://instavar.com/research/tts/breeze-tts-2-lora-full-sft-singapore-english)

Both Hugging Face repositories are gated, non-commercial research releases.
Their model cards document the exact base revision, selected checkpoint,
training scope, checksums, evaluation limits, licence, and required notices.

## What is implemented

| Capability | Implementation |
| --- | --- |
| Supervised labels | Reconstructs text and 16-codebook audio targets from an exact transcript and target WAV |
| Feasibility gate | One BF16 forward and backward step, finite losses, nonzero family gradients, changed weights, and fresh-process reload |
| LoRA | Backbone, depth decoder, text projection, depth-input projection, and output projection targets |
| LoRA lifecycle | Trainable-parameter receipt, checkpoint, resume, adapter export, merge, and fresh-process merged reload |
| Adapter release runtime | Manifest-driven adapter loading with base revision, base-file, and adapter checksum validation |
| Full SFT | BF16 synthesis model with frozen codec and text encoder, FP32-master SGD or Adafactor, family learning-rate multipliers, and bounded checkpoints |
| Trainable text encoder | Optional full-SFT text encoder with `--train-text-encoder` and its own `--text-encoder-lr-multiplier` (codec stays frozen) |
| Full-SFT sweeps | JSON plans, multiple seeds, independent schedule horizons, validation-only trials, and lightweight finalist exports |
| Multi-speaker data | Per-source sampling weights (`--source-weights`) and speaker-disjoint validation (`--speaker-disjoint-validation`) |
| New language support | Nepali/Devanagari manifest validation (NFC, zero-width characters), tokenizer byte-fallback fail-loud, and training/inference token-id parity |
| Evaluation | Matched prompts and seeds, ASR (configurable backend/language/normalization), WER + CER, speaker similarity, acoustic diagnostics, confidence intervals, and an opaque blind-listening pack |
| Safety and reproducibility | Refuses output overwrite, hashes source audio and artifacts, records Git state, writes atomic receipts, and handles SIGTERM at checkpoint boundaries |

These tools were exercised on an NVIDIA RTX 3090 Ti. That establishes the
documented code paths on one 24 GB CUDA system, not general convergence or model
quality on every dataset or GPU.

## Install

Use Linux, Python 3.11, and a CUDA GPU. The dependency pins match the upstream
runtime.

```bash
git clone https://github.com/instavar/breeze-tts2-finetuning.git
cd breeze-tts2-finetuning
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Evaluation additionally needs `requirements-eval.txt` (faster-whisper, librosa,
speechbrain). Do not install these into a system Python; use the project venv
or `uv`.

Obtain Breeze TTS 2 separately from its official distribution after reading and
accepting its model agreement. Do not add the checkpoint to this repository.

## Dataset manifest

Create separate train and validation JSONL files. Each row has an audio path and
its exact transcript:

```json
{"audio":"/data/speaker/0001.wav","text":"The exact words spoken in this file."}
```

Rows may optionally declare `speaker` and `source` for multi-speaker data:

```json
{"audio":"/data/spk3/0042.wav","text":"नेपालमा स्वागत छ।","speaker":"spk3","source":"nepali-corpus"}
```

Use clean recordings and only material for which you have all necessary rights
and consent. Keep the validation recordings disjoint from the training
recordings.

### Manifest validation and tokenizer checks

Before caching, validate manifests offline (no model weights needed):

```bash
# Reject non-NFC text, zero-width characters, and empty/missing fields
python -m training.manifest_validator --manifest /data/train.jsonl

# Fail loudly if the tokenizer cannot encode Devanagari natively
python -m training.tokenizer_stats \
  --manifest /data/train.jsonl --model-root "$BREEZE_MODEL_ROOT"
```

The tokenizer-stats script exits non-zero if any byte-fallback token is found,
which means part of the transcript would be degraded into raw bytes rather than
encoded natively.

## Prepare deterministic targets

```bash
export BREEZE_MODEL_ROOT=/models/Breeze-TTS-2
export BREEZE_TRAIN_MANIFEST=/data/train.jsonl
export BREEZE_VALIDATION_MANIFEST=/data/validation.jsonl
export BREEZE_CACHE_ROOT=/runs/cache-v1

bash scripts/prepare_cache.sh --train-limit 1024 --validation-limit 128
```

For multi-speaker data with speaker-disjoint validation:

```bash
bash scripts/prepare_cache.sh \
  --speaker-disjoint-validation \
  --source-weights "nepali-corpus=2.0,singapore=1.0" \
  --train-limit 1024 \
  --validation-limit 128
```

The cache stores model-ready tensors and a receipt containing hashes and source
revision information. Treat it as sensitive if the source dataset is sensitive.

## Run LoRA

```bash
export BREEZE_RUN_ROOT=/runs/lora-r8
bash scripts/run_lora.sh \
  --rank 8 \
  --alpha 16 \
  --max-steps 1000 \
  --gradient-accumulation 4 \
  --learning-rate 2e-4 \
  --save-every 250
```

To also adapt text-encoder modules, pass `--lora-text-encoder` with
`--lora-text-encoder-targets` (comma-separated module-name substrings found in
`named_modules`, e.g. `layers.0.self_attn.q_proj`). The adapter release manifest
records these targets so inference reload applies the identical target set.

Resume by using a new output root and passing the prior checkpoint explicitly:

```bash
bash scripts/run_lora.sh \
  --resume-checkpoint /runs/lora-r8/checkpoint-step-000250 \
  --max-steps 1000
```

Adapter verification and merge are separate so a failed verification cannot
overwrite the training run:

```bash
python -m training.real_lora_verify \
  --model-root "$BREEZE_MODEL_ROOT" \
  --cache-root "$BREEZE_CACHE_ROOT" \
  --training-root /runs/lora-r8 \
  --merged-output /runs/lora-r8-merged

python -m training.real_lora_merged_smoke \
  --cache-root "$BREEZE_CACHE_ROOT" \
  --training-root /runs/lora-r8 \
  --merged-model /runs/lora-r8-merged
```

Published adapters can also be loaded without creating a merged checkpoint:

```bash
python infer.py "$BREEZE_MODEL_ROOT" \
  --adapter /models/sg-narration-lora-r8 \
  --base-revision <exact-base-revision> \
  --text "The train arrives in five minutes." \
  --output output.wav
```

The adapter manifest pins the base revision and required base-model file hashes.
Loading fails closed if any pinned identity check differs.

## Run full SFT

Start with the one-example feasibility gate before committing to a real run:

```bash
export BREEZE_TRAIN_AUDIO=/data/speaker/0001.wav
export BREEZE_TRAIN_TRANSCRIPT='The exact words spoken in this file.'
export BREEZE_RUN_ROOT=/runs/full-sft-smoke
bash scripts/run_full_sft_smoke.sh
```

Then run multi-example full SFT:

```bash
export BREEZE_RUN_ROOT=/runs/full-sft
bash scripts/run_full_sft.sh \
  --optimizer fp32_master_sgd \
  --max-steps 1000 \
  --gradient-accumulation 4 \
  --learning-rate 2e-5 \
  --save-every 250
```

To train the text encoder (full SFT) in addition to the synthesis families, pass
`--train-text-encoder` with `--text-encoder-lr-multiplier` (default 1.0). The
codec remains frozen regardless. Checkpoints record which families were trained.

See [training details](docs/TRAINING.md) before choosing an optimizer or copying
one of the included sweep plans.

## Evaluate before selecting

Do not choose a checkpoint from training loss alone. The repository supports:

- validation-based checkpoint selection;
- matched base, LoRA, and full-SFT generation;
- ASR word-error and character-error diagnostics;
- ECAPA speaker-similarity diagnostics;
- pitch, energy, pause, and duration diagnostics;
- bootstrap confidence intervals; and
- blind listening packs with a mode-`0600` private key.

ASR is configurable: backend, model, language, device, compute type, and text
normalization (`ascii` or `unicode`). The default (faster-whisper `large-v3`,
`language=en`) is tuned for English and is **not validated for Nepali/Devanagari**
— this is flagged explicitly on startup and per-sample. For Nepali targets use
`--text-normalization unicode` and a Nepali-capable ASR model/language. WER and
CER are both reported.

See [evaluation](docs/EVALUATION.md) for the evaluation sequence and what each
measurement does not prove.

## License boundary

Repository source is provided under Apache License 2.0. Breeze TTS 2 model
materials, derivative models, adapters, checkpoints, and self-hosted outputs are
governed separately by the BreezeBlue Research and Non-Commercial License.

The source license does not grant a right to download, use, distribute, or use
Breeze model materials commercially. See [model license boundary](MODEL_LICENSE.md)
and [release boundaries](docs/RELEASE_BOUNDARIES.md).

The repository also includes a fail-closed release-bundle builder. See
[model release operations](docs/RELEASING_MODELS.md).

## Acknowledgments

- [BreezeBlue](https://breezeblue.ai/) for Breeze TTS 2 and its upstream PyTorch runtime
- [Qwen](https://github.com/QwenLM/Qwen3-TTS) for the Qwen3-TTS audio tokenizer used by Breeze
- The open-source libraries listed in `requirements.txt`

## Citation

See [`CITATION.cff`](CITATION.cff).
