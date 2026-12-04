#!/usr/bin/env bash
# Recommended Full SFT config for Nepali (raw Devanagari) fine-tuning
# Based on Articulatio-DE (German) and PT-BR findings:
# - text_encoder LR multiplier 0.1-0.25 (low LR for text_encoder)
# - backbone/depth_decoder LR 1e-5 to 2e-5
# - Freeze: audio_tokenizer (always), text_encoder.embed_tokens (recommended)
# - Train: text_encoder (26 layers), text_encoder_proj, backbone_model (attn+MLP), depth_decoder (attn+MLP), projections

set -euo pipefail

: "${BREEZE_MODEL_ROOT:?Set BREEZE_MODEL_ROOT to a Breeze TTS 2 checkpoint directory}"
: "${BREEZE_CACHE_ROOT:?Set BREEZE_CACHE_ROOT to a completed supervised cache}"
: "${BREEZE_RUN_ROOT:?Set BREEZE_RUN_ROOT to a new output directory}"

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

# Full SFT with text_encoder training
# text_encoder LR multiplier 0.15 (low LR to preserve multilingual priors)
# backbone/depth_decoder LR multiplier 1.0

exec python -m training.real_full_sft \
  --model-root "$BREEZE_MODEL_ROOT" \
  --cache-root "$BREEZE_CACHE_ROOT" \
  --output-root "$BREEZE_RUN_ROOT" \
  --train-text-encoder \
  --text-encoder-lr-multiplier 0.15 \
  --backbone-lr-multiplier 1.0 \
  --depth-decoder-lr-multiplier 1.0 \
  --text-projection-lr-multiplier 1.0 \
  --other-synthesis-lr-multiplier 1.0 \
  --optimizer fp32_master_sgd \
  --learning-rate 1.5e-5 \
  --warmup-steps 100 \
  --max-steps 2000 \
  --gradient-accumulation 8 \
  --save-every 250 \
  --validation-examples 64 \
  --max-gradient-norm 1.0 \
  --save-policy interval \
  --seed 42 \
  "$@"