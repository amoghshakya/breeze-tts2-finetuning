#!/usr/bin/env bash
# Recommended LoRA config for Nepali (raw Devanagari) fine-tuning
# Based on Articulatio-DE (German) and PT-BR findings:
# - rank 64, alpha 128 (or rank 32, alpha 64 with --use-rslora)
# - attn + MLP on text_encoder, backbone_model, depth_decoder
# - LR 2e-5 to 5e-5 (lower than accent adaptation default 2e-4)
# - text_encoder LR multiplier ~0.1-0.25 for full SFT, or LoRA on all 26 layers

set -euo pipefail

: "${BREEZE_MODEL_ROOT:?Set BREEZE_MODEL_ROOT to a Breeze TTS 2 checkpoint directory}"
: "${BREEZE_CACHE_ROOT:?Set BREEZE_CACHE_ROOT to a completed supervised cache}"
: "${BREEZE_RUN_ROOT:?Set BREEZE_RUN_ROOT to a new output directory}"

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

# LoRA on text_encoder (all 26 layers) + backbone + depth_decoder + projections
# Targets: self_attn.q_proj,k_proj,v_proj,o_proj + mlp.gate_proj,up_proj,down_proj
TEXT_ENCODER_TARGETS="self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj"

exec python -m training.real_lora \
  --model-root "$BREEZE_MODEL_ROOT" \
  --cache-root "$BREEZE_CACHE_ROOT" \
  --output-root "$BREEZE_RUN_ROOT" \
  --lora-text-encoder \
  --lora-text-encoder-targets "$TEXT_ENCODER_TARGETS" \
  --rank 64 \
  --alpha 128 \
  --learning-rate 3e-5 \
  --warmup-steps 100 \
  --max-steps 2000 \
  --gradient-accumulation 16 \
  --save-every 250 \
  --validation-examples 64 \
  --max-gradient-norm 1.0 \
  --seed 42 \
  "$@"