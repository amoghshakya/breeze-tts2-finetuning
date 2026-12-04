from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from training.model_loading import load_eager_config, load_tokenizer
from training.supervised_example import (
    NEUTRAL_INSTRUCTIONS,
    build_ref_clone_tata_example,
    build_ref_edit_tata_example,
    build_supervised_example,
    build_tts_instruction_example,
    example_summary,
)


@dataclass(frozen=True)
class ManifestRow:
    line_number: int
    audio: Path
    text: str
    speaker: str = "S0"
    source: str = "default"


# Default prompt-type mix for multi-speaker voice cloning training
DEFAULT_PROMPT_MIX = {
    "ref_edit_tata": 0.75,
    "ref_clone_tata": 0.10,
    "tts_instruction": 0.10,
    "tts_plain": 0.05,
}

# Speaker IDs that should never be used as reference sources (fallback/unassigned)
EXCLUDED_REF_SPEAKERS = {"S0", "unassigned", "unknown", "diarization_fallback"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_row_key(row: ManifestRow, seed: int) -> str:
    payload = f"{seed}\0{row.audio}\0{row.text}".encode()
    return hashlib.sha256(payload).hexdigest()


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            value = json.loads(line)
            audio = Path(value["audio"])
            text = str(value["text"]).strip()
            if not text:
                raise ValueError(f"empty transcript at {path}:{line_number}")
            if not audio.is_file():
                raise FileNotFoundError(
                    f"missing audio at {path}:{line_number}: {audio}"
                )
            speaker = str(value.get("speaker", "S0"))
            source = str(value.get("source", "default"))
            rows.append(ManifestRow(line_number, audio, text, speaker, source))
    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    return rows


def select_rows(rows: list[ManifestRow], *, limit: int, seed: int) -> list[ManifestRow]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if limit > len(rows):
        raise ValueError(f"limit {limit} exceeds manifest rows {len(rows)}")
    return sorted(rows, key=lambda row: stable_row_key(row, seed))[:limit]


def parse_source_weights(value: str) -> dict[str, float]:
    """Parse a ``name=weight,name=weight`` string into per-source sampling weights.

    Returns an empty dict when ``value`` is empty, which callers treat as
    uniform (byte-for-byte identical to the legacy sampling).
    """
    weights: dict[str, float] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"source weight must be name=weight: {part!r}")
        name, weight = part.split("=", 1)
        weights[name.strip()] = float(weight.strip())
    return weights


def select_rows_speaker_disjoint(
    train_rows: list[ManifestRow],
    validation_rows: list[ManifestRow],
    *,
    train_limit: int,
    validation_limit: int,
    seed: int,
) -> tuple[list[ManifestRow], list[ManifestRow]]:
    """Select train and validation rows with speaker-disjoint validation.

    Validation rows whose speaker also appears in the training rows are dropped
    before selection, so no speaker is present in both splits. This is used
    alongside (not instead of) the existing utterance-disjoint split: train and
    validation already come from separate manifests, and this filter additionally
    removes speaker overlap.
    """

    train_speakers = {row.speaker for row in train_rows}
    disjoint_validation = [
        row for row in validation_rows if row.speaker not in train_speakers
    ]
    if not disjoint_validation:
        raise ValueError(
            "speaker-disjoint validation left no validation rows; "
            "every validation speaker also appears in training"
        )
    train_selected = select_rows(train_rows, limit=train_limit, seed=seed)
    validation_selected = select_rows(
        disjoint_validation, limit=validation_limit, seed=seed + 1
    )
    return train_selected, validation_selected


def weighted_example_index(
    micro_step: int,
    sources: list[str],
    source_weights: dict[str, float],
    seed: int,
) -> int:
    """Deterministically pick a row index with per-source sampling weights.

    ``sources`` is parallel to the example rows. Sources are drawn in proportion
    to their weight; a row within the chosen source is selected by rotating
    through that source's rows. With empty (uniform) weights callers should keep
    using :func:`example_index` so default behaviour stays byte-for-byte
    identical.
    """

    groups: dict[str, list[int]] = {}
    for index, source in enumerate(sources):
        groups.setdefault(source, []).append(index)
    ordered_sources = sorted(groups)
    weights = torch.tensor(
        [float(source_weights.get(source, 1.0)) for source in ordered_sources],
        dtype=torch.float64,
    )
    probs = weights / weights.sum()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + micro_step)
    source_idx = int(torch.multinomial(probs, 1, generator=generator).item())
    source_rows = groups[ordered_sources[source_idx]]
    return source_rows[micro_step % len(source_rows)]


def parse_prompt_mix(value: str) -> dict[str, float]:
    """Parse a ``type=weight,type=weight`` string into prompt-type sampling weights.

    Returns an empty dict when ``value`` is empty, which callers treat as
    the DEFAULT_PROMPT_MIX.
    """
    weights: dict[str, float] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"prompt mix weight must be type=weight: {part!r}")
        name, weight = part.split("=", 1)
        weights[name.strip()] = float(weight.strip())
    return weights


def build_ref_pool(rows: list[ManifestRow]) -> dict[str, list[ManifestRow]]:
    """Group train rows by speaker for reference sampling.

    Excludes speakers in EXCLUDED_REF_SPEAKERS from being used as references.
    """
    pool: dict[str, list[ManifestRow]] = {}
    for row in rows:
        if row.speaker in EXCLUDED_REF_SPEAKERS:
            continue
        pool.setdefault(row.speaker, []).append(row)
    return pool


def sample_ref_row(
    ref_pool: dict[str, list[ManifestRow]],
    speaker: str,
    target_audio: Path,
    *,
    seed: int,
    micro_step: int,
) -> ManifestRow | None:
    """Sample a reference row for the given speaker.

    Returns a row with the same speaker but different audio file.
    Returns None if no suitable reference exists (e.g., single-utterance speaker).
    """
    candidates = ref_pool.get(speaker, [])
    if not candidates:
        return None
    # Filter out the target audio itself (no self-reference)
    candidates = [r for r in candidates if r.audio != target_audio]
    if not candidates:
        return None
    # Deterministic selection
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + micro_step + 1000000)
    idx = int(torch.randint(len(candidates), (1,), generator=generator).item())
    return candidates[idx]


def sample_prompt_type(
    prompt_mix: dict[str, float],
    *,
    seed: int,
    micro_step: int,
) -> str:
    """Sample a prompt type according to the configured mix weights."""
    if not prompt_mix:
        prompt_mix = DEFAULT_PROMPT_MIX
    types = sorted(prompt_mix)
    weights = torch.tensor([float(prompt_mix[t]) for t in types], dtype=torch.float64)
    probs = weights / weights.sum()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + micro_step + 2000000)
    idx = int(torch.multinomial(probs, 1, generator=generator).item())
    return types[idx]


def get_neutral_instruction(source: str) -> str:
    """Get the neutral instruction for a source's language.

    Heuristic: if source contains 'ne' or 'nepali', use Nepali; else English.
    """
    src_lower = source.lower()
    if "ne" in src_lower or "nepali" in src_lower:
        return NEUTRAL_INSTRUCTIONS["ne"]
    return NEUTRAL_INSTRUCTIONS["en"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic Breeze supervised-example cache"
    )
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=1024)
    parser.add_argument("--validation-limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--speaker-disjoint-validation",
        action="store_true",
        default=False,
        help="drop validation rows whose speaker also appears in training",
    )
    parser.add_argument(
        "--source-weights",
        type=str,
        default="",
        help="per-source training sampling weights as name=weight,name=weight; "
        "empty means uniform sampling (identical to legacy behaviour)",
    )
    parser.add_argument(
        "--prompt-mix",
        type=str,
        default="",
        help="prompt-type sampling weights as type=weight,type=weight; "
        "empty means default multi-condition mix (ref_edit_tata=0.75,ref_clone_tata=0.10,tts_instruction=0.10,tts_plain=0.05)",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def build_split(
    *,
    split: str,
    rows: list[ManifestRow],
    output_root: Path,
    tokenizer: Any,
    audio_tokenizer: Any,
    config: Any,
    prompt_mix: dict[str, float] | None = None,
    seed: int = 42,
    ref_pool: dict[str, list[ManifestRow]] | None = None,
) -> list[dict[str, Any]]:
    split_root = output_root / split
    split_root.mkdir(parents=True, exist_ok=False)
    receipt_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        prompt_type = sample_prompt_type(prompt_mix or {}, seed=seed, micro_step=index)
        instruction = get_neutral_instruction(row.source)

        if prompt_type == "tts_plain":
            example = build_supervised_example(
                tokenizer,
                audio_tokenizer,
                config,
                audio_path=row.audio,
                transcript=row.text,
                speaker=row.speaker,
            )
            ref_info = None

        elif prompt_type == "tts_instruction":
            example = build_tts_instruction_example(
                tokenizer,
                audio_tokenizer,
                config,
                audio_path=row.audio,
                transcript=row.text,
                speaker=row.speaker,
                instruction=instruction,
            )
            ref_info = None

        elif prompt_type == "ref_clone_tata":
            ref_row = None
            if ref_pool is not None:
                ref_row = sample_ref_row(ref_pool, row.speaker, row.audio, seed=seed, micro_step=index)
            if ref_row is None:
                # Fallback to tts_plain if no reference available
                example = build_supervised_example(
                    tokenizer,
                    audio_tokenizer,
                    config,
                    audio_path=row.audio,
                    transcript=row.text,
                    speaker=row.speaker,
                )
                prompt_type = "tts_plain_fallback"
                ref_info = None
            else:
                example = build_ref_clone_tata_example(
                    tokenizer,
                    audio_tokenizer,
                    config,
                    audio_path=row.audio,
                    transcript=row.text,
                    speaker=row.speaker,
                    ref_audio_path=ref_row.audio,
                    ref_text=ref_row.text,
                )
                ref_info = {
                    "ref_manifest_line": ref_row.line_number,
                    "ref_audio": str(ref_row.audio),
                    "ref_text": ref_row.text,
                }

        elif prompt_type == "ref_edit_tata":
            ref_row = None
            if ref_pool is not None:
                ref_row = sample_ref_row(ref_pool, row.speaker, row.audio, seed=seed, micro_step=index)
            if ref_row is None:
                # Fallback to tts_instruction if no reference available
                example = build_tts_instruction_example(
                    tokenizer,
                    audio_tokenizer,
                    config,
                    audio_path=row.audio,
                    transcript=row.text,
                    speaker=row.speaker,
                    instruction=instruction,
                )
                prompt_type = "tts_instruction_fallback"
                ref_info = None
            else:
                example = build_ref_edit_tata_example(
                    tokenizer,
                    audio_tokenizer,
                    config,
                    audio_path=row.audio,
                    transcript=row.text,
                    speaker=row.speaker,
                    ref_audio_path=ref_row.audio,
                    ref_text=ref_row.text,
                    instruction=instruction,
                )
                ref_info = {
                    "ref_manifest_line": ref_row.line_number,
                    "ref_audio": str(ref_row.audio),
                    "ref_text": ref_row.text,
                }

        else:
            raise ValueError(f"Unknown prompt type: {prompt_type}")

        artifact = split_root / f"{index:06d}.pt"
        torch.save(example, artifact)
        receipt_row: dict[str, Any] = {
            "index": index,
            "manifest_line": row.line_number,
            "artifact": str(artifact.relative_to(output_root)),
            "audio": str(row.audio),
            "audio_sha256": sha256_file(row.audio),
            "transcript_sha256": hashlib.sha256(row.text.encode()).hexdigest(),
            "speaker": row.speaker,
            "source": row.source,
            "prompt_type": prompt_type,
            "instruction": instruction if prompt_type in ("tts_instruction", "ref_edit_tata") else None,
            "example": example_summary(example, config),
        }
        if ref_info:
            receipt_row.update(ref_info)
        receipt_rows.append(receipt_row)

        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f"{split}: prepared {index + 1}/{len(rows)}", flush=True)
    return receipt_rows


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite cache: {args.output_root}")
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("real-data preparation requires an available CUDA device")

    partial_root = args.output_root.with_name(args.output_root.name + ".partial")
    if partial_root.exists():
        raise FileExistsError(f"stale partial cache requires review: {partial_root}")
    partial_root.mkdir(parents=True, exist_ok=False)

    source_root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty_paths = subprocess.check_output(
        ["git", "-C", str(source_root), "status", "--short"], text=True
    ).splitlines()
    if dirty_paths:
        raise RuntimeError(f"source repository must be clean: {dirty_paths}")

    train_rows = read_manifest(args.train_manifest)
    validation_rows = read_manifest(args.validation_manifest)
    source_weights = parse_source_weights(args.source_weights)
    prompt_mix = parse_prompt_mix(args.prompt_mix)

    if args.speaker_disjoint_validation:
        train_rows, validation_rows = select_rows_speaker_disjoint(
            train_rows,
            validation_rows,
            train_limit=args.train_limit,
            validation_limit=args.validation_limit,
            seed=args.seed,
        )
    else:
        train_rows = select_rows(
            train_rows, limit=args.train_limit, seed=args.seed
        )
        validation_rows = select_rows(
            validation_rows,
            limit=args.validation_limit,
            seed=args.seed + 1,
        )

    # Build reference pool from train rows (after selection) for cross-clip sampling
    ref_pool = build_ref_pool(train_rows)

    started_at = time.time()
    torch.cuda.set_device(args.device)
    config = load_eager_config(args.model_root)
    tokenizer = load_tokenizer(args.model_root)
    from qwen_tts import Qwen3TTSTokenizer

    audio_tokenizer = Qwen3TTSTokenizer.from_pretrained(
        str(args.model_root / "audio_tokenizer"), device_map=args.device
    )
    splits = {
        "train": build_split(
            split="train",
            rows=train_rows,
            output_root=partial_root,
            tokenizer=tokenizer,
            audio_tokenizer=audio_tokenizer,
            config=config,
            prompt_mix=prompt_mix,
            seed=args.seed,
            ref_pool=ref_pool,
        ),
        "validation": build_split(
            split="validation",
            rows=validation_rows,
            output_root=partial_root,
            tokenizer=tokenizer,
            audio_tokenizer=audio_tokenizer,
            config=config,
            prompt_mix={"tts_plain": 1.0},  # validation uses plain tts_plain only (no ref sampling)
            seed=args.seed + 1,
            ref_pool=None,
        ),
    }
    del audio_tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "schema_version": 1,
        "status": "deterministic_supervised_cache_complete",
        "source": {
            "repository": str(source_root),
            "revision": revision,
            "model_root": str(args.model_root),
            "train_manifest": str(args.train_manifest),
            "train_manifest_sha256": sha256_file(args.train_manifest),
            "validation_manifest": str(args.validation_manifest),
            "validation_manifest_sha256": sha256_file(args.validation_manifest),
        },
        "selection": {
            "seed": args.seed,
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "speaker_disjoint_validation": args.speaker_disjoint_validation,
            "source_weights": source_weights,
            "prompt_mix": prompt_mix if prompt_mix else DEFAULT_PROMPT_MIX,
        },
        "splits": splits,
        "runtime": {
            "elapsed_seconds": time.time() - started_at,
            "device": torch.cuda.get_device_name(args.device),
        },
        "interpretation_boundary": (
            "The cache binds selected manifest rows to supervised tensors. It does "
            "not establish transcript correctness, contributor identity, model "
            "quality, or split generalisation."
        ),
    }
    receipt_path = partial_root / "cache-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    partial_root.rename(args.output_root)
    print(json.dumps({"status": receipt["status"], "output": str(args.output_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
