"""Manifest validator for Breeze supervised training data.

This is an opt-in, offline check. It is NOT wired into training, so with no
invocation the repository behavior stays byte-for-byte identical.

Run as:
    python -m training.manifest_validator --manifest data/train.jsonl [--audio-root data/] [--output report.json]

Checks performed per row:
  - the transcript text is in Unicode NFC normalization;
  - no zero-width or other control/format characters lurk in the text;
  - the audio and text fields are present and non-empty;
  - (optionally) the referenced audio file exists on disk.

All problems are collected and reported in a single JSON report; the process
exits non-zero when any problem is found.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

# Zero-width / invisible codepoints that must never appear in a transcript.
ZERO_WIDTH_CODEPOINTS = {
    0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER",
    0x200D: "ZERO WIDTH JOINER",
    0xFEFF: "BYTE ORDER MARK",
}

# Unicode general categories treated as suspicious inside a transcript, except
# common separators that may legitimately appear internally.
_SUSPICIOUS_CATEGORIES = {"Cc", "Cf"}
_ALLOWED_CONTROL = {"\t", "\n", "\r"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a Breeze supervised training manifest."
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="JSONL manifest path"
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help=(
            "Directory to resolve relative audio paths against "
            "(default: the manifest's parent directory)"
        ),
    )
    parser.add_argument(
        "--no-check-audio-exists",
        action="store_true",
        help="skip checking that each audio file exists on disk",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the JSON validation report to this path",
    )
    return parser.parse_args()


def _audio_root_for(manifest: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    return manifest.resolve().parent


def _text_problems(text: str) -> list[dict[str, Any]]:
    """Return validation problems found inside a single transcript string."""
    problems: list[dict[str, Any]] = []
    if unicodedata.normalize("NFC", text) != text:
        problems.append(
            {
                "kind": "non_nfc",
                "detail": "text is not in Unicode NFC normalization",
            }
        )
    reported: set[tuple[str, int]] = set()
    for ch in text:
        cp = ord(ch)
        category = unicodedata.category(ch)
        details: list[tuple[str, dict[str, Any]]] = []
        if cp in ZERO_WIDTH_CODEPOINTS:
            details.append(
                (
                    "zero_width",
                    {
                        "char": ch,
                        "codepoint": f"U+{cp:04X}",
                        "name": ZERO_WIDTH_CODEPOINTS[cp],
                        "category": category,
                    },
                )
            )
        elif category in _SUSPICIOUS_CATEGORIES and ch not in _ALLOWED_CONTROL:
            details.append(
                (
                    "control_or_format",
                    {
                        "char": ch,
                        "codepoint": f"U+{cp:04X}",
                        "name": unicodedata.name(ch, ""),
                        "category": category,
                    },
                )
            )
        for kind, detail in details:
            key = (kind, cp)
            if key in reported:
                continue
            reported.add(key)
            problems.append({"kind": kind, **detail})
    return problems


def _iter_manifest_rows(manifest: Path) -> list[dict[str, Any]]:
    """Leniently parse a JSONL manifest so every problem can be reported.

    Unlike training.real_data.read_manifest (which raises on the first bad
    row), this collector keeps going and surfaces every defective row.
    """
    rows: list[dict[str, Any]] = []
    with manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                rows.append(
                    {
                        "line": line_number,
                        "audio": None,
                        "text": "",
                        "raw": stripped,
                        "problems": [
                            {"kind": "invalid_json", "detail": str(exc)}
                        ],
                    }
                )
                continue
            if not isinstance(value, dict):
                rows.append(
                    {
                        "line": line_number,
                        "audio": None,
                        "text": "",
                        "raw": stripped,
                        "problems": [
                            {
                                "kind": "not_an_object",
                                "detail": f"manifest row is a {type(value).__name__}, not a JSON object",
                            }
                        ],
                    }
                )
                continue
            audio = value.get("audio")
            text = value.get("text")
            problems: list[dict[str, Any]] = []
            if not isinstance(audio, str) or not audio.strip():
                problems.append(
                    {"kind": "missing_audio_field", "detail": "audio field is absent or empty"}
                )
            if not isinstance(text, str) or not text.strip():
                problems.append(
                    {"kind": "missing_text_field", "detail": "text field is absent or empty"}
                )
            else:
                problems.extend(_text_problems(text))
            rows.append(
                {
                    "line": line_number,
                    "audio": audio if isinstance(audio, str) else None,
                    "text": text if isinstance(text, str) else "",
                    "problems": problems,
                }
            )
    return rows


def main() -> int:
    args = parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {args.manifest}")

    audio_root = _audio_root_for(args.manifest, args.audio_root)
    rows = _iter_manifest_rows(args.manifest)

    failures = 0
    row_details: list[dict[str, Any]] = []
    for row in rows:
        audio = row["audio"]
        audio_path = Path(audio) if audio else None
        if audio_path is not None and not audio_path.is_absolute():
            audio_path = audio_root / audio_path
        audio_exists = audio_path is not None and audio_path.is_file()
        if not args.no_check_audio_exists and not audio_exists:
            row["problems"].append(
                {
                    "kind": "missing_audio_file",
                    "detail": f"audio file not found: {audio_path}",
                }
            )

        failures += len(row["problems"])
        row_details.append(
            {
                "line": row["line"],
                "audio": row["audio"],
                "audio_exists": audio_exists,
                "text": row["text"],
                "problems": row["problems"],
            }
        )

    report: dict[str, Any] = {
        "schema_version": 1,
        "manifest": str(args.manifest),
        "audio_root": str(audio_root),
        "row_count": len(rows),
        "failures": failures,
        "rows": row_details,
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(report_text, encoding="utf-8")
    else:
        sys.stdout.write(report_text)

    if failures:
        print(
            f"manifest validation FAILED: {failures} problem(s) across {len(rows)} row(s)",
            file=sys.stderr,
        )
        return 1
    print(f"manifest validation OK: {len(rows)} row(s), no problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
