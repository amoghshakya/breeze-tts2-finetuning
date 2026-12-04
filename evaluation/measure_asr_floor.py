"""Measure ASR error floor on ground-truth Nepali validation audio.

This script runs the configured ASR backend (default: faster-whisper large-v3)
on REAL Nepali audio files with their ground-truth transcripts, establishing
the "floor" - the best possible WER/CER the ASR can achieve on this content.

This is critical for interpreting Breeze TTS 2 evaluation results:
- If Whisper gets 15% WER on REAL Nepali speech, a Breeze model getting 20% WER
  on GENERATED Nepali speech is actually good (only 5% degradation).
- If Whisper gets 40% WER on REAL Nepali speech, the ASR itself is unreliable
  and WER is not a trustworthy metric for this language.

Run as:
    python -m evaluation.measure_asr_floor \
        --manifest /path/to/validation_manifest.jsonl \
        [--asr-backend faster_whisper] [--asr-model large-v3] \
        [--asr-language ne] [--asr-device cpu] [--asr-compute-type int8] \
        [--text-normalization unicode]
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
    DEFAULT_ASR_MODEL,
    TEXT_NORMALIZATION_CHOICES,
    compute_metrics,
    needs_nepali_caution,
    nepali_caution,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load JSONL manifest, returning list of {audio, text, speaker, source}."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            audio = Path(value["audio"])
            text = str(value.get("text", "")).strip()
            if not audio.is_file():
                raise FileNotFoundError(f"manifest line {line_number}: audio not found: {audio}")
            if not text:
                raise ValueError(f"manifest line {line_number}: empty transcript")
            rows.append({
                "audio": audio,
                "text": text,
                "speaker": value.get("speaker", "S0"),
                "source": value.get("source", "default"),
                "line_number": line_number,
            })
    return rows


def load_asr_backend(
    *,
    backend: str,
    model: str,
    device: str,
    compute_type: str,
) -> Any:
    """Load the configured ASR backend with local_files_only=True (fail-closed)."""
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
        description="Measure ASR error floor on ground-truth Nepali validation audio"
    )
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL manifest with audio/text")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL file (default: manifest_dir/asr_floor_results.jsonl)",
    )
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
        default="ne",
        help="language passed to ASR transcriber (default: ne for Nepali)",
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
        default="unicode",
        choices=TEXT_NORMALIZATION_CHOICES,
        help="text normalization: 'ascii' or 'unicode' (default: unicode for Nepali CER)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit number of samples (for quick testing)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.manifest.is_file():
        print(f"manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    rows = load_manifest(args.manifest)
    if args.limit:
        rows = rows[:args.limit]

    output_path = args.output or (args.manifest.parent / "asr_floor_results.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results to support resume
    completed: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                completed[row["audio_sha256"]] = row

    model = load_asr_backend(
        backend=args.asr_backend,
        model=args.asr_model,
        device=args.asr_device,
        compute_type=args.asr_compute_type,
    )

    # Print caution if using English ASR for Nepali content
    if args.asr_language.lower() == "en":
        caution = nepali_caution(
            backend=args.asr_backend,
            model=args.asr_model,
            language=args.asr_language,
        )
        print(caution, file=sys.stderr, flush=True)

    print(f"Measuring ASR floor on {len(rows)} ground-truth audio files...", file=sys.stderr, flush=True)

    wers = []
    cers = []

    for i, row in enumerate(rows, 1):
        audio_path = row["audio"]
        target_text = row["text"]
        audio_hash = sha256(audio_path)

        if audio_hash in completed:
            print(f"  [{i}/{len(rows)}] skip verified {audio_path.name}", flush=True)
            existing = completed[audio_hash]
            if existing["wer"] is not None:
                wers.append(existing["wer"])
            if existing["cer"] is not None:
                cers.append(existing["cer"])
            continue

        segments, info = model.transcribe(
            str(audio_path),
            language=args.asr_language,
            beam_size=5,
            vad_filter=False,
        )
        hypothesis = " ".join(segment.text.strip() for segment in segments).strip()

        metrics = compute_metrics(
            target_text, hypothesis, normalization=args.text_normalization
        )
        flag_nepali = needs_nepali_caution(target_text, asr_language=args.asr_language)

        result = {
            "index": row["line_number"],
            "audio": str(audio_path),
            "audio_sha256": audio_hash,
            "speaker": row["speaker"],
            "source": row["source"],
            "asr_backend": args.asr_backend,
            "asr_model": args.asr_model,
            "asr_language": args.asr_language,
            "asr_device": args.asr_device,
            "asr_compute_type": args.asr_compute_type,
            "detected_language": info.language,
            "detected_language_probability": info.language_probability,
            "text_normalization": args.text_normalization,
            "target_text": target_text,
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
            "interpretation_boundary": "This is the ASR error floor on REAL audio. Breeze TTS generated audio WER/CER should be compared against this baseline.",
        }

        # Append atomically
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        completed[audio_hash] = result

        if metrics["wer"] is not None:
            wers.append(metrics["wer"])
        if metrics["cer"] is not None:
            cers.append(metrics["cer"])

        print(
            f"  [{i}/{len(rows)}] {audio_path.name} "
            f"wer={metrics['wer']:.4f} cer={metrics['cer']:.4f} "
            f"detected_lang={info.language}({info.language_probability:.2f})",
            flush=True,
        )

    # Summary statistics
    print("\n" + "=" * 60, file=sys.stderr, flush=True)
    print("ASR FLOOR SUMMARY", file=sys.stderr, flush=True)
    print("=" * 60, file=sys.stderr, flush=True)
    print(f"Samples processed: {len(rows)}", file=sys.stderr, flush=True)
    print(f"ASR: {args.asr_backend} {args.asr_model} lang={args.asr_language}", file=sys.stderr, flush=True)
    print(f"Normalization: {args.text_normalization}", file=sys.stderr, flush=True)

    if wers:
        print(f"\nWER: mean={sum(wers)/len(wers):.4f} "
              f"min={min(wers):.4f} max={max(wers):.4f} "
              f"median={sorted(wers)[len(wers)//2]:.4f}", file=sys.stderr, flush=True)
    else:
        print("\nWER: no valid samples", file=sys.stderr, flush=True)

    if cers:
        print(f"CER: mean={sum(cers)/len(cers):.4f} "
              f"min={min(cers):.4f} max={max(cers):.4f} "
              f"median={sorted(cers)[len(cers)//2]:.4f}", file=sys.stderr, flush=True)
    else:
        print("CER: no valid samples", file=sys.stderr, flush=True)

    print(f"\nResults written to: {output_path}", file=sys.stderr, flush=True)
    print("=" * 60, file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())