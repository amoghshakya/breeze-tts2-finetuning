"""Tests for the tokenizer-stats logic.

Exercises ``training.tokenizer_stats.compute_tokenizer_stats`` with a fake
tokenizer so byte-fallback / unk / length statistics are verified without
needing real model weights or a GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

from training.tokenizer_stats import compute_tokenizer_stats


class _StatsTokenizer:
    unk_token_id = 2

    def __call__(self, text, *, add_special_tokens=True, return_tensors=None):
        ids = []
        for ch in text:
            if ch == "\ufffd":
                ids.append(self.unk_token_id)  # unk
            elif ord(ch) >= 0x0900:  # Devanagari range -> byte-fallback token
                ids.append(9000)  # will decode to a byte-fallback token
            else:
                ids.append(3 + ord(ch))
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, ids):
        out = []
        for i in ids:
            if i == self.unk_token_id:
                out.append("[UNK]")
            elif i == 9000:
                out.append("<0xE0>")
            else:
                out.append(f"tok{i}")
        return out


def _row(text: str):
    return SimpleNamespace(text=text)


def test_compute_tokenizer_stats_reports_lengths_and_fallbacks() -> None:
    tokenizer = _StatsTokenizer()
    rows = [
        _row("abc"),            # 3 native tokens, 1 word
        _row("a\ufffd b"),      # 1 unk + 3 native tokens, 2 words
        _row("नमस्ते"),          # 5 byte-fallback tokens, 1 word
    ]
    stats = compute_tokenizer_stats(tokenizer, rows)

    assert stats["rows"] == 3
    assert stats["total_tokens"] == 3 + 4 + len(rows[2].text)
    assert stats["total_words"] == 1 + 2 + 1
    assert stats["tokens_per_word"] == stats["total_tokens"] / stats["total_words"]
    assert stats["max_token_length"] == max(3, 4, len(rows[2].text))
    assert stats["unk_count"] == 1
    assert stats["byte_fallback_count"] == sum(
        1 for ch in rows[2].text if ord(ch) >= 0x0900
    )
    assert stats["p95_token_length"] > 0


def test_byte_fallback_is_detected() -> None:
    tokenizer = _StatsTokenizer()
    devanagari = "नमस्ते"
    stats = compute_tokenizer_stats(tokenizer, [_row(devanagari)])
    expected = sum(1 for ch in devanagari if ord(ch) >= 0x0900)
    assert stats["byte_fallback_count"] == expected
    assert stats["byte_fallback_count"] > 0  # fail-loud condition


def test_no_byte_fallback_passes() -> None:
    tokenizer = _StatsTokenizer()
    stats = compute_tokenizer_stats(tokenizer, [_row("abc")])
    assert stats["byte_fallback_count"] == 0
    assert stats["unk_count"] == 0
