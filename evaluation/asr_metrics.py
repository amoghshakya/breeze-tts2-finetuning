"""Pure ASR scoring helpers: text normalization, WER and CER.

This module has no third-party ASR dependency so it can be unit-tested without
downloading a whisper model. ``evaluation/evaluate_asr.py`` wires these
helpers to a configurable backend.

Defaults are the historical behaviour: ASCII word normalization for WER. CER
requires the ``unicode`` normalization so Devanagari/Nepali characters survive
scoring; the default keeps byte-for-byte identical WER-only output.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT_ASR_BACKEND = "faster_whisper"
DEFAULT_ASR_MODEL = "large-v3"
DEFAULT_ASR_LANGUAGE = "en"
DEFAULT_ASR_DEVICE = "cpu"
DEFAULT_ASR_COMPUTE_TYPE = "int8"
DEFAULT_TEXT_NORMALIZATION = "ascii"

TEXT_NORMALIZATION_CHOICES = ("ascii", "unicode")

# The default faster-whisper large-v3 backend is tuned for English and is not
# validated for Nepali/Devanagari. This message is surfaced to users so the
# limitation is explicit, not assumed away.
DEFAULT_BACKEND_NEPALI_NOTICE = (
    "ASR backend '{backend}' model '{model}' (language={language}) is not "
    "validated for Nepali/Devanagari; treat WER/CER for non-English scripts "
    "as indicative only, not as pronunciation or quality evidence."
)


def _strip_parentheses(text: str) -> str:
    return re.sub(r"\([^)]*\)", " ", text)


def _ascii_alnum(text: str) -> str:
    """Keep only ASCII letters and digits (drops Devanagari and punctuation)."""
    return "".join(ch for ch in text if ("a" <= ch <= "z") or ("0" <= ch <= "9"))


def normalize_text(
    text: str, *, normalization: str = DEFAULT_TEXT_NORMALIZATION
) -> tuple[list[str], list[str]]:
    """Return ``(word_tokens, char_tokens)`` for a normalization mode.

    ``ascii`` keeps only [a-z0-9] (historical WER behaviour; Devanagari is
    dropped, so CER is undefined for Nepali targets under this mode).
    ``unicode`` keeps Unicode letters/digits on whitespace-split words and
    alphanumeric characters, so CER is meaningful for Devanagari.
    """
    if normalization not in TEXT_NORMALIZATION_CHOICES:
        raise ValueError(
            f"unsupported text normalization: {normalization!r}; "
            f"expected one of {TEXT_NORMALIZATION_CHOICES}"
        )
    text = _strip_parentheses(text.lower())
    if normalization == "ascii":
        words = re.findall(r"[a-z0-9]+", text)
        chars = list(_ascii_alnum(text))
    else:  # unicode
        words = text.split()
        chars = [ch for ch in text if ch.isalnum()]
    return words, chars


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for ref_index, ref_item in enumerate(reference, start=1):
        current = [ref_index]
        for hyp_index, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hyp_index] + 1,
                    previous[hyp_index - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def rate(reference: list[str], hypothesis: list[str]) -> float | None:
    if not reference:
        return None
    return edit_distance(reference, hypothesis) / len(reference)


def compute_metrics(
    target: str, hypothesis: str, *, normalization: str = DEFAULT_TEXT_NORMALIZATION
) -> dict[str, Any]:
    """Compute WER and CER for a target/hypothesis pair.

    Returns ``target_words``, ``hypothesis_words``, ``word_error_count``,
    ``wer``, ``target_chars``, ``hypothesis_chars``, ``char_error_count``,
    ``cer`` and the ``normalization`` used. Rates are ``None`` when the
    normalized reference is empty.
    """
    target_words, target_chars = normalize_text(
        target, normalization=normalization
    )
    hypothesis_words, hypothesis_chars = normalize_text(
        hypothesis, normalization=normalization
    )
    word_error_count = edit_distance(target_words, hypothesis_words)
    char_error_count = edit_distance(target_chars, hypothesis_chars)
    return {
        "normalization": normalization,
        "target_words": target_words,
        "hypothesis_words": hypothesis_words,
        "target_word_count": len(target_words),
        "hypothesis_word_count": len(hypothesis_words),
        "word_error_count": word_error_count,
        "wer": rate(target_words, hypothesis_words),
        "target_chars": target_chars,
        "hypothesis_chars": hypothesis_chars,
        "target_char_count": len(target_chars),
        "hypothesis_char_count": len(hypothesis_chars),
        "char_error_count": char_error_count,
        "cer": rate(target_chars, hypothesis_chars),
    }


def needs_nepali_caution(target_text: str, *, asr_language: str) -> bool:
    """True when the default English ASR configuration is being applied to
    likely-Nepali content and the mismatch should be flagged explicitly."""
    if asr_language and asr_language.lower() != "en":
        return False
    return any(ord(ch) > 0x007F for ch in target_text)


def nepali_caution(
    *, backend: str, model: str, language: str
) -> str:
    return DEFAULT_BACKEND_NEPALI_NOTICE.format(
        backend=backend, model=model, language=language
    )
