# AGENTS.md — Instavar Breeze TTS 2 fine-tuning

## What this repo is

Independent, source-only companion for LoRA and full supervised fine-tuning of
Breeze TTS 2 (T5Gemma2 text encoder → Qwen3 backbone → depth decoder over 16
codebooks at 12.5 Hz; Qwen3-TTS audio codec at 24 kHz). No model weights,
adapters, checkpoints, audio, or generated speech are included.

## Environment / package management

- Use `uv` for package management. Do not modify system-level packages.
- Python 3.11 (see `.python-version`).
- Install: `uv sync` or `python -m pip install -r requirements.txt`.
- Evaluation extras: `requirements-eval.txt` (faster-whisper, librosa,
  speechbrain).
- Tests run with `.venv/bin/python -m pytest -q` (CPU only).
- Lint: `uv run ruff check training evaluation` (or `.venv/bin/python -m ruff check training evaluation`).
- Public tree contract: `bash scripts/check_public_tree.sh`.

## GPU constraint

All `training/real_*.py` scripts (cache prep, LoRA, full SFT, verify, merge,
release) are CUDA-gated and require a GPU. There is **no GPU locally**. CPU-only
unit tests and logic checks are safe to run; anything touching `real_*` must run
on the cloud training GPU.

## Safety rules (hard)

- Every new behavior is behind an explicit flag/config option. With defaults,
  behavior must stay byte-for-byte identical to the current repo.
- Never weaken safety features: no-output-overwrite, hashing, receipts,
  fail-closed base-revision / file-hash checks. If a change requires touching
  them, STOP and ask the user.
- Do not invent module names, config keys, or file paths. Read them from the
  code or `print named_modules`. If you can't verify something, say "unverified".
- Do not download weights unless a stage requires it. Do not commit data,
  weights, or checkpoints.
- Run the existing test suite before the first edit and after every stage.
- `real_*.main` require a clean git tree (`git status --short` empty). New files
  are currently untracked (`uv.lock`, `.python-version` pre-existed). On the
  cloud GPU, `git add` the new source files (not data/weights/checkpoints)
  before running training.

## Key directories

- `training/` — cache prep (`real_data.py`), LoRA (`real_lora.py`, `lora.py`),
  full SFT (`real_full_sft.py`), optimizer admission, release bundle, smoke
  tests, `training/tests/`.
- `breeze_infer/` — inference runtime, templates, adapter loading (fail-closed).
- `models/` — Breeze model, config, backbone factory, fast streaming.
- `evaluation/` — ASR (`evaluate_asr.py`, `asr_metrics.py`), ECAPA, acoustics,
  blind pack, summarization; `evaluation/tests/`.
- `configs/` — fast streaming warmup profile.
- `scripts/` — `run_lora.sh`, `run_full_sft.sh`, `prepare_cache.sh`, etc.

## Recent work (Nepali / Devanagari support)

Done in 4 stages, all behind flags with defaults unchanged:

1. **Data/text guards**: `training/manifest_validator.py` (NFC, zero-width,
   empty fields), `training/tokenizer_stats.py` (byte-fallback fail-loud),
   token-id parity test (`training/tests/test_text_token_parity.py`).
2. **Trainable families**: `--train-text-encoder` +
   `--text-encoder-lr-multiplier` (full SFT); `--lora-text-encoder` +
   `--lora-text-encoder-targets` (LoRA); per-family receipt counts; checkpoint
   records trained families (`real_full_sft_text_encoder_smoke.py` for cloud
   smoke test).
3. **Multi-speaker data**: per-row `speaker`/`source` in manifests
   (`real_data.py`), `--source-weights`, `--speaker-disjoint-validation`.
4. **Nepali evaluation**: configurable ASR backend/language/normalization,
   WER + CER (`evaluation/asr_metrics.py`, `evaluate_asr.py`), explicit Nepali
   caution for default English ASR.

## Conventions

- Conventional commits (`feat(scope): ...`, terse, no fluff — see
  `caveman-commit` skill convention).
- Ruff line-length 88, target py311; lint only `F`, `I` rules.
- README.md, NOTICE, LICENSE, MODEL_LICENSE.md must be present and non-empty
  (`check_public_tree.sh`).
- Do not track model/audio/tensor artifacts in git.
