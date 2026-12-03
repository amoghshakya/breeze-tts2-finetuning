from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training.real_data import (
    ManifestRow,
    select_rows,
    select_rows_speaker_disjoint,
    weighted_example_index,
)
from training.real_lora import example_index, lr_multiplier
from training.supervised_example import (
    IGNORE_INDEX,
    make_supervised_labels,
    normalize_audio_tokens,
)

CONFIG = SimpleNamespace(audio_token_id=20, audio_eos_token_id=21)


def test_labels_supervise_audio_placeholders_only() -> None:
    input_ids = torch.tensor([[3, 4, 20, 20, 21]])
    labels = make_supervised_labels(input_ids, CONFIG)
    assert labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, 20, 20, IGNORE_INDEX]]


def test_labels_require_audio_placeholders() -> None:
    with pytest.raises(ValueError, match="no audio placeholder"):
        make_supervised_labels(torch.tensor([[3, 4, 21]]), CONFIG)


def test_labels_require_one_eos_per_example() -> None:
    with pytest.raises(ValueError, match="exactly one audio EOS"):
        make_supervised_labels(torch.tensor([[3, 20, 21, 21]]), CONFIG)


def test_labels_require_rank_two_input() -> None:
    with pytest.raises(ValueError, match="rank 2"):
        make_supervised_labels(torch.tensor([3, 20, 21]), CONFIG)


def test_audio_token_ids_are_normalized_to_long() -> None:
    tokens = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int16)
    normalized = normalize_audio_tokens(tokens)
    assert normalized.dtype == torch.long
    assert normalized.tolist() == tokens.tolist()


def test_audio_token_ids_reject_floating_point_values() -> None:
    with pytest.raises(TypeError, match="integer IDs"):
        normalize_audio_tokens(torch.zeros((1, 2, 3), dtype=torch.float32))


def test_manifest_selection_is_seeded_and_stable(tmp_path) -> None:
    rows = [
        ManifestRow(index, tmp_path / f"{index}.wav", f"row {index}")
        for index in range(1, 8)
    ]
    first = select_rows(rows, limit=4, seed=42)
    second = select_rows(list(reversed(rows)), limit=4, seed=42)
    assert first == second
    assert select_rows(rows, limit=4, seed=43) != first


def test_example_schedule_is_resume_derivable() -> None:
    uninterrupted = [example_index(step, 7, seed=42) for step in range(20)]
    resumed = [example_index(step, 7, seed=42) for step in range(9)] + [
        example_index(step, 7, seed=42) for step in range(9, 20)
    ]
    assert uninterrupted == resumed
    assert sorted(uninterrupted[:7]) == list(range(7))


def test_learning_rate_multiplier_warms_then_decays() -> None:
    values = [lr_multiplier(step, warmup_steps=2, max_steps=10) for step in range(10)]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(1.0)
    assert values[-1] < values[2]


def _manifest_row(line, audio, text, speaker="S0", source="default"):
    return ManifestRow(line, Path(audio), text, speaker=speaker, source=source)


def test_manifest_row_defaults_speaker_and_source() -> None:
    row = ManifestRow(1, Path("a.wav"), "hello")
    assert row.speaker == "S0"
    assert row.source == "default"


def test_select_rows_speaker_disjoint_excludes_overlapping_speakers(tmp_path) -> None:
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "b.wav").write_bytes(b"")
    (tmp_path / "c.wav").write_bytes(b"")
    train_rows = [
        _manifest_row(1, tmp_path / "a.wav", "one", speaker="spk1", source="src1"),
        _manifest_row(2, tmp_path / "b.wav", "two", speaker="spk2", source="src1"),
    ]
    validation_rows = [
        _manifest_row(3, tmp_path / "a.wav", "three", speaker="spk1", source="src1"),
        _manifest_row(4, tmp_path / "c.wav", "four", speaker="spk3", source="src2"),
    ]
    train_sel, val_sel = select_rows_speaker_disjoint(
        train_rows,
        validation_rows,
        train_limit=2,
        validation_limit=1,
        seed=42,
    )
    train_speakers = {row.speaker for row in train_sel}
    val_speakers = {row.speaker for row in val_sel}
    assert train_speakers.isdisjoint(val_speakers)
    assert "spk3" in val_speakers
    assert "spk1" not in val_speakers


def test_select_rows_speaker_disjoint_raises_when_no_rows_remain(tmp_path) -> None:
    (tmp_path / "a.wav").write_bytes(b"")
    train_rows = [
        _manifest_row(1, tmp_path / "a.wav", "one", speaker="spk1", source="src1")
    ]
    validation_rows = [
        _manifest_row(2, tmp_path / "a.wav", "two", speaker="spk1", source="src1")
    ]
    with pytest.raises(ValueError, match="left no validation rows"):
        select_rows_speaker_disjoint(
            train_rows, validation_rows, train_limit=1, validation_limit=1, seed=42
        )


def test_weighted_example_index_is_deterministic() -> None:
    sources = ["src_a"] * 4 + ["src_b"] * 2
    first = [
        weighted_example_index(step, sources, {"src_a": 1.0, "src_b": 1.0}, seed=7)
        for step in range(12)
    ]
    second = [
        weighted_example_index(step, sources, {"src_a": 1.0, "src_b": 1.0}, seed=7)
        for step in range(12)
    ]
    assert first == second
    assert all(0 <= idx < len(sources) for idx in first)


def test_weighted_example_index_skips_weight_zero_source() -> None:
    sources = ["src_a"] * 4 + ["src_b"] * 2
    indices = [
        weighted_example_index(step, sources, {"src_a": 1.0, "src_b": 0.0}, seed=7)
        for step in range(20)
    ]
    assert all(sources[idx] == "src_a" for idx in indices)


def test_weighted_example_index_favours_heavier_source() -> None:
    sources = ["src_a"] * 4 + ["src_b"] * 4
    counts = {"src_a": 0, "src_b": 0}
    for step in range(200):
        idx = weighted_example_index(step, sources, {"src_a": 9.0, "src_b": 1.0}, seed=3)
        counts[sources[idx]] += 1
    assert counts["src_a"] > counts["src_b"]


def test_parse_source_weights() -> None:
    from training.real_data import parse_source_weights

    assert parse_source_weights("") == {}
    assert parse_source_weights("src_a=2.0,src_b=1.0") == {"src_a": 2.0, "src_b": 1.0}
    with pytest.raises(ValueError, match="name=weight"):
        parse_source_weights("src_a")
