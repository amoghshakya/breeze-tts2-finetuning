"""Smoke test: full-SFT with an optional trainable text encoder.

Runs 20-60 steps on a tiny manifest, checkpoints, reloads in a fresh process,
and confirms the text-encoder weights actually changed (hash before/after) only
when ``--train-text-encoder`` is on.

This script requires CUDA and real Breeze weights; it is intended to run on the
cloud training GPU, not locally. With ``--train-text-encoder`` omitted it is a
no-op relative to the baseline full-SFT smoke (default behavior unchanged).

Usage (cloud GPU):
    python -m training.real_full_sft_text_encoder_smoke \
        --model-root $BREEZE_MODEL_ROOT \
        --cache-root $BREEZE_CACHE_ROOT \
        --output-root $BREEZE_RUN_ROOT \
        --steps 30 \
        --train-text-encoder \
        --text-encoder-lr-multiplier 0.5

Run twice (flag on / flag off) and compare the text-encoder hash receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from training.full_sft_smoke import family_for_name
from training.model_loading import load_training_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_encoder_tensor_hashes(model: torch.nn.Module) -> dict[str, str]:
    """SHA-256 of every text_encoder parameter, for before/after comparison."""
    hashes: dict[str, str] = {}
    for name, parameter in model.named_parameters():
        if family_for_name(name) != "text_encoder":
            continue
        raw = parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke test full-SFT with an optional trainable text encoder"
    )
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--validation-examples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--train-text-encoder",
        action="store_true",
        default=False,
        help="train the text encoder; when off it stays frozen (baseline)",
    )
    parser.add_argument(
        "--text-encoder-lr-multiplier", type=float, default=1.0
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("this smoke test requires an available CUDA device")
    if args.steps <= 0 or args.save_every <= 0 or args.steps % args.save_every:
        raise ValueError("steps must be positive and save-every must divide steps")

    args.output_root.mkdir(parents=True, exist_ok=True)

    # Hash the text encoder before training (fresh load from model root).
    before_model = load_training_model(
        args.model_root,
        device=args.device,
        train_text_encoder=args.train_text_encoder,
    )
    before_hashes = text_encoder_tensor_hashes(before_model)
    del before_model
    torch.cuda.empty_cache()

    # Run one bounded full-SFT training run in a subprocess.
    cmd = [
        sys.executable, "-m", "training.real_full_sft",
        "--model-root", str(args.model_root),
        "--cache-root", str(args.cache_root),
        "--output-root", str(args.output_root),
        "--device", args.device,
        "--max-steps", str(args.steps),
        "--save-every", str(args.save_every),
        "--validation-examples", str(args.validation_examples),
        "--seed", str(args.seed),
        "--learning-rate", str(args.learning_rate),
    ]
    if args.train_text_encoder:
        cmd += ["--train-text-encoder", "--text-encoder-lr-multiplier", str(args.text_encoder_lr_multiplier)]

    t0 = time.time()
    completed = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), text=True, capture_output=True)
    elapsed = time.time() - t0
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise RuntimeError(f"full-SFT run exited {completed.returncode}")

    # Reload the final checkpoint in a fresh process and hash text encoder again.
    final_checkpoint = args.output_root / f"checkpoint-step-{args.steps:06d}"
    if not final_checkpoint.is_dir():
        raise FileNotFoundError(f"final checkpoint not found: {final_checkpoint}")

    after_model = load_training_model(
        final_checkpoint,
        device=args.device,
        train_text_encoder=args.train_text_encoder,
    )
    after_hashes = text_encoder_tensor_hashes(after_model)

    changed = [
        name for name in before_hashes if before_hashes[name] != after_hashes.get(name)
    ]
    receipt = {
        "schema_version": 1,
        "status": "full_sft_text_encoder_smoke_complete",
        "train_text_encoder": args.train_text_encoder,
        "steps": args.steps,
        "elapsed_seconds": elapsed,
        "text_encoder_tensor_count": len(before_hashes),
        "text_encoder_tensors_changed": len(changed),
        "changed_tensors": changed,
        "before_hashes": before_hashes,
        "after_hashes": after_hashes,
    }
    receipt_path = args.output_root / "text_encoder_smoke_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    if args.train_text_encoder:
        if not changed:
            raise RuntimeError(
                "--train-text-encoder was set but no text_encoder tensor changed; "
                "the flag did not take effect"
            )
    else:
        if changed:
            raise RuntimeError(
                "--train-text-encoder was not set but text_encoder tensors changed; "
                "default behavior must stay byte-for-byte identical"
            )

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
