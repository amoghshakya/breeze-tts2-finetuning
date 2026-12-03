"""Tokenizer statistics over a supervised manifest.

This is an opt-in, offline diagnostic. It is NOT wired into training, so with
no invocation the repository behavior stays byte-for-byte identical.

Run as:
    python -m training.tokenizer_stats --manifest data/train.jsonl --model-root /path/to/model [--output stats.json]

Computes:
  - tokens per word, max token length, p95 token length;
  - unk token count;
  - byte-fallback count (tokens matching the ``<0xNN>`` sentencepiece fallback).

Fails loudly (non-zero exit) when any byte-fallback token is found: that means
the tokenizer cannot encode part of the transcript natively and Nepali/Devanagari
glyphs would be degraded into raw bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from training.model_loading import load_tokenizer
from training.real_data import ManifestRow, read_manifest

BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute tokenizer statistics over a supervised manifest."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL manifest path")
    parser.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="model directory containing the text tokenizer",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the JSON statistics report to this path",
    )
    return parser.parse_args()


def _ids_list(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    value = list(value)
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(v) for v in value]


def _percentile(sorted_values: list[int], p: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_values[int(k)])
    return float(
        sorted_values[int(f)] * (c - k) + sorted_values[int(c)] * (k - f)
    )


def compute_tokenizer_stats(
    tokenizer: Any, rows: list[ManifestRow]
) -> dict[str, Any]:
    """Compute tokenizer statistics over manifest rows.

    Separated from ``main`` so it can be exercised with a fake tokenizer in
    unit tests without needing real model weights.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    total_tokens = 0
    total_words = 0
    token_lengths: list[int] = []
    byte_fallback = 0
    unk_count = 0
    for row in rows:
        text = row.text
        encoded = tokenizer(text, add_special_tokens=True)
        ids = _ids_list(encoded["input_ids"])
        total_tokens += len(ids)
        total_words += len(text.split())
        token_lengths.append(len(ids))
        try:
            tokens = tokenizer.convert_ids_to_tokens(ids)
        except Exception:  # pragma: no cover - defensive for stub tokenizers
            tokens = [str(token_id) for token_id in ids]
        for token_id, token in zip(ids, tokens):
            if unk_id is not None and token_id == unk_id:
                unk_count += 1
            if isinstance(token, str) and BYTE_FALLBACK_RE.match(token):
                byte_fallback += 1
    token_lengths_sorted = sorted(token_lengths)
    return {
        "schema_version": 1,
        "rows": len(token_lengths),
        "total_tokens": total_tokens,
        "total_words": total_words,
        "tokens_per_word": (total_tokens / total_words) if total_words else None,
        "max_token_length": max(token_lengths_sorted) if token_lengths_sorted else 0,
        "p95_token_length": _percentile(token_lengths_sorted, 95),
        "unk_count": unk_count,
        "byte_fallback_count": byte_fallback,
    }


def main() -> int:
    args = parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {args.manifest}")
    tokenizer = load_tokenizer(args.model_root)
    rows = read_manifest(args.manifest)
    stats = compute_tokenizer_stats(tokenizer, rows)

    report: dict[str, Any] = {
        "manifest": str(args.manifest),
        "model_root": str(args.model_root),
        "stats": stats,
    }
    report_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report_text, encoding="utf-8")
    else:
        sys.stdout.write(report_text)

    if stats["byte_fallback_count"] > 0:
        print(
            f"tokenizer stats FAILED: {stats['byte_fallback_count']} "
            "byte-fallback token(s) found; the transcript contains characters the "
            "text tokenizer cannot encode natively",
            file=sys.stderr,
        )
        return 1
    print("tokenizer stats OK: no byte-fallback tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
