"""ASR evaluation for matched Breeze audio.

Configurable ASR backend / model / language / device / compute type and text
normalization. Reports both WER (word error rate) and CER (character error
rate).

The default configuration (faster-whisper large-v3, language="en") is tuned
for English and is NOT validated for Nepali/Devanagari; this is flagged
explicitly on startup and per-sample when the target contains non-ASCII text.

Run as:
    python -m evaluation.evaluate_asr --run-root <run> \
        [--asr-backend faster_whisper] [--asr-model large-v3] \
        [--asr-language en] [--asr-device cpu] [--asr-compute-type int8] \
        [--text-normalization ascii|unicode]

The default flags reproduce the historical behaviour byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from evaluation.asr_metrics import (
    DEFAULT_ASR_BACKEND,
    DEFAULT_ASR_COMPUTE_TYPE,
    DEFAULT_ASR_DEVICE,
    DEFAULT_ASR_LANGUAGE,
    DEFAULT_ASR_MODEL,
    DEFAULT_TEXT_NORMALIZATION,
    TEXT_NORMALIZATION_CHOICES,
    compute_metrics,
    needs_nepali_caution,
    nepali_caution,
)

# English lexical probes carried over from the historical run; kept for
# continuity but not meaningful for Nepali/Devanagari targets.
LEXICAL_PROBES = ("tanjong pagar", "sze min", "jalan membina", "paiseh")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def condition_id(path: Path) -> str:
    return path.name.split("__seed-", 1)[0]


def load_asr_backend(
    *,
    backend: str,
    model: str,
    device: str,
    compute_type: str,
) -> Any:
    """Load the configured ASR backend. No weights are downloaded.

    ``local_files_only=True`` keeps fail-closed behaviour: a missing local
    model raises rather than silently fetching from the network.
    """
    if backend != "faster_whisper":
        raise ValueError(
            f"unsupported ASR backend: {backend!r}; only 'faster_whisper' is implemented"
        )
    from faster_whisper import WhisperModel

    return WhisperModel(
        model,
        device=device,
        compute_type=compute_type,
        local_files_only=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASR evaluation (WER + CER) for matched Breeze audio"
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--asr-backend",
        default=DEFAULT_ASR_BACKEND,
        help="ASR backend identifier (only 'faster_whisper' is implemented)",
    )
    parser.add_argument(
        "--asr-model",
        default=DEFAULT_ASR_MODEL,
        help="ASR model name or local path",
    )
    parser.add_argument(
        "--asr-language",
        default=DEFAULT_ASR_LANGUAGE,
        help="language passed to the ASR transcriber",
    )
    parser.add_argument(
        "--asr-device",
        default=DEFAULT_ASR_DEVICE,
        help="device the ASR model runs on",
    )
    parser.add_argument(
        "--asr-compute-type",
        default=DEFAULT_ASR_COMPUTE_TYPE,
        help="ASR compute type (e.g. int8, float16)",
    )
    parser.add_argument(
        "--text-normalization",
        default=DEFAULT_TEXT_NORMALIZATION,
        choices=TEXT_NORMALIZATION_CHOICES,
        help=(
            "text normalization: 'ascii' (historical, [a-z0-9] words; CER "
            "undefined for Devanagari) or 'unicode' (keeps Unicode, enables "
            "meaningful CER for Nepali)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    manifest = json.loads(
        (args.run_root / "prompt-manifest.json").read_text(encoding="utf-8")
    )
    targets = {row["condition_id"]: row["text"] for row in manifest["conditions"]}
    output_path = args.run_root / "metrics" / "asr-results.jsonl"
    completed: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                completed[row["sample_id"]] = row

    model = load_asr_backend(
        backend=args.asr_backend,
        model=args.asr_model,
        device=args.asr_device,
        compute_type=args.asr_compute_type,
    )

    # Explicit, one-time caution: the default English ASR configuration is not
    # validated for Nepali/Devanagari.
    caution = nepali_caution(
        backend=args.asr_backend,
        model=args.asr_model,
        language=args.asr_language,
    )
    print(caution, file=sys.stderr, flush=True)

    audio_files = sorted(
        path
        for path in (args.run_root / "audio").glob("*/*.wav")
        if not path.name.startswith(".")
    )
    for audio_path in audio_files:
        sample_id = f"{audio_path.parent.name}/{audio_path.stem}"
        audio_hash = sha256(audio_path)
        if sample_id in completed:
            if completed[sample_id]["audio_sha256"] != audio_hash:
                raise RuntimeError(f"audio changed after ASR: {sample_id}")
            print(f"skip verified {sample_id}", flush=True)
            continue
        cid = condition_id(audio_path)
        target = targets[cid]
        segments, info = model.transcribe(
            str(audio_path),
            language=args.asr_language,
            beam_size=5,
            vad_filter=False,
        )
        hypothesis = " ".join(segment.text.strip() for segment in segments).strip()

        metrics = compute_metrics(
            target, hypothesis, normalization=args.text_normalization
        )
        flag_nepali = needs_nepali_caution(
            target, asr_language=args.asr_language
        )

        normalized_hypothesis = " ".join(metrics["hypothesis_words"])
        exact_probe_hits = {
            probe: probe in normalized_hypothesis
            for probe in LEXICAL_PROBES
            if probe in " ".join(metrics["target_words"])
        }
        terminal_words = metrics["target_words"][-5:]
        terminal_overlap = (
            sum(word in metrics["hypothesis_words"][-12:] for word in terminal_words)
            / len(terminal_words)
            if terminal_words
            else None
        )
        row = {
            "sample_id": sample_id,
            "model_id": audio_path.parent.name,
            "condition_id": cid,
            "audio_path": str(audio_path),
            "audio_sha256": audio_hash,
            "asr_backend": args.asr_backend,
            "asr_model": args.asr_model,
            "asr_language": args.asr_language,
            "asr_device": args.asr_device,
            "asr_compute_type": args.asr_compute_type,
            "detected_language": info.language,
            "detected_language_probability": info.language_probability,
            "text_normalization": args.text_normalization,
            "target_text": target,
            "hypothesis": hypothesis,
            "nepali_caution": flag_nepali,
            "target_word_count": metrics["target_word_count"],
            "hypothesis_word_count": metrics["hypothesis_word_count"],
            "word_count_ratio": (
                len(metrics["hypothesis_words"]) / metrics["target_word_count"]
                if metrics["target_word_count"]
                else None
            ),
            "word_error_count": metrics["word_error_count"],
            "wer": metrics["wer"],
            "target_char_count": metrics["target_char_count"],
            "hypothesis_char_count": metrics["hypothesis_char_count"],
            "char_error_count": metrics["char_error_count"],
            "cer": metrics["cer"],
            "exact_lexical_probe_hits": exact_probe_hits,
            "terminal_five_word_overlap": terminal_overlap,
            "interpretation_boundary": "ASR recognition evidence is not pronunciation, accent, identity, or naturalness evidence.",
        }
        append_jsonl(output_path, row)
        completed[sample_id] = row
        print(
            f"completed {sample_id} wer={row['wer']} cer={row['cer']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
