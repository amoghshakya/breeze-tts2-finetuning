"""Unit tests for ASR scoring helpers (no ASR model download required)."""

from __future__ import annotations

from evaluation.asr_metrics import (
    DEFAULT_TEXT_NORMALIZATION,
    TEXT_NORMALIZATION_CHOICES,
    compute_metrics,
    edit_distance,
    needs_nepali_caution,
    nepali_caution,
    normalize_text,
)


def test_edit_distance_known_values() -> None:
    assert edit_distance([], []) == 0
    assert edit_distance(["a"], []) == 1
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1


def test_normalize_text_ascii_drops_devanagari() -> None:
    words, chars = normalize_text("नमस्ते hello", normalization="ascii")
    assert words == ["hello"]
    assert chars == list("hello")


def test_normalize_text_unicode_keeps_devanagari() -> None:
    words, chars = normalize_text("नमस्ते hello", normalization="unicode")
    assert "नमस्ते" in words
    assert "hello" in words
    assert all(ch.isalnum() for ch in chars)


def test_normalize_text_rejects_bad_mode() -> None:
    try:
        normalize_text("x", normalization="bogus")
    except ValueError as exc:
        assert "unsupported text normalization" in str(exc)
    else:  # pragma: no cover - ValueError expected
        raise AssertionError("expected ValueError")


def test_default_normalization_is_ascii() -> None:
    assert DEFAULT_TEXT_NORMALIZATION == "ascii"
    assert "ascii" in TEXT_NORMALIZATION_CHOICES


def test_compute_metrics_ascii_matches_historical_wer() -> None:
    metrics = compute_metrics("hello world", "hello", normalization="ascii")
    assert metrics["wer"] == 1 / 2  # one substitution/deletion of "world"
    assert metrics["cer"] is not None
    assert metrics["normalization"] == "ascii"


def test_compute_metrics_cer_none_when_ascii_reference_empty() -> None:
    # Devanagari target drops to empty under ascii normalization -> CER undefined.
    metrics = compute_metrics("नमस्ते", "नमस्ते", normalization="ascii")
    assert metrics["target_word_count"] == 0
    assert metrics["wer"] is None
    assert metrics["cer"] is None


def test_compute_metrics_unicode_cer_for_devanagari() -> None:
    metrics = compute_metrics("नमस्ते", "नमस्ते", normalization="unicode")
    assert metrics["wer"] == 0.0
    assert metrics["cer"] == 0.0
    assert metrics["target_char_count"] > 0


def test_compute_metrics_unicode_cer_detects_substitution() -> None:
    metrics = compute_metrics("नमस्ते", "नमस्ते1", normalization="unicode")
    assert 0.0 < metrics["cer"] <= 1.0
    assert metrics["char_error_count"] == 1


def test_nepali_caution_flags_non_ascii_target_with_english_language() -> None:
    assert needs_nepali_caution("नमस्ते", asr_language="en") is True
    assert needs_nepali_caution("hello", asr_language="en") is False
    assert needs_nepali_caution("नमस्ते", asr_language="ne") is False


def test_nepali_caution_message() -> None:
    message = nepali_caution(
        backend="faster_whisper", model="large-v3", language="en"
    )
    assert "not validated for Nepali/Devanagari" in message
    assert "large-v3" in message
    assert "language=en" in message
