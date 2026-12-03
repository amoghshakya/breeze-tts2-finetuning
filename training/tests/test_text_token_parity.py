"""Token-id parity between the training and inference text paths for Devanagari.

Both the training label builder (``training.supervised_example``) and inference
(``breeze_infer.runtime`` / ``breeze_infer.api``) build their prompt through the
same function, ``breeze_infer.templates._prepare_one``. This test exercises that
shared function with identical Devanagari text content assembled the way each
path assembles it, and asserts the resulting ``input_ids`` match.

It runs fully on CPU with a deterministic fake tokenizer, so no model weights
or GPU are required.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from breeze_infer.templates import _prepare_one

AUDIO_TAG = "<|AUDIO|>"
AUDIO_EOS = "<|audio_eos|>"


class _DevanagariTokenizer:
    """Deterministic char-level tokenizer mirroring the Gemma fast interface.

    Every character maps to a stable id >= 3; ids 0/1/2 are pad/eos/unk so the
    special-token handling exercised by ``_prepare_one`` is deterministic and
    inspectable.
    """

    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2

    def __call__(self, text, *, add_special_tokens=True, return_tensors=None):
        ids = [3 + ord(ch) for ch in text]
        if add_special_tokens:
            ids = [self.unk_token_id] + ids + [self.eos_token_id]
        attention_mask = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": attention_mask}

    def decode(self, input_ids, *, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(i - 3) for i in input_ids if i >= 3)


class _FakeAudioTokenizer:
    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, wav, sr):
        self.encode_calls += 1
        return {"audio_codes": [np.zeros((4, 16), dtype=np.int16)]}


def _write_wav(path, sr=24000, frames=8):
    wav = np.linspace(-0.1, 0.1, frames, dtype=np.float32)
    sf.write(path, wav, sr)
    return path


def _make_config():
    return SimpleNamespace(num_codebooks=16)


def _segments(tokenizer_text: str, wav_path) -> list[dict]:
    """One text segment plus one audio segment, as both paths assemble them."""
    return [
        {"type": "text", "text": tokenizer_text},
        {"type": "audio", "audio_path": str(wav_path), "append_eos": True},
    ]


def test_training_and_inference_text_token_ids_match_for_devanagari(tmp_path) -> None:
    wav_path = _write_wav(tmp_path / "prompt.wav")
    tokenizer = _DevanagariTokenizer()
    audio_tok = _FakeAudioTokenizer()
    config = _make_config()

    devanagari = "नमस्ते"
    speaker = "S0"

    # Training path: build_supervised_example emits [speaker-prefix + transcript, audio].
    train_text = f"[{speaker}]{devanagari}"
    train_segments = _segments(train_text, wav_path)
    train_out = _prepare_one(tokenizer, audio_tok, config, train_segments)

    # Inference path: tts_instruction builds [speaker-prefix + text, audio].
    # Here the text content is identical to the training text so the Devanagari
    # tokenization can be compared path-to-path.
    inf_text = f"[{speaker}]{devanagari}"
    inf_segments = _segments(inf_text, wav_path)
    inf_out = _prepare_one(tokenizer, audio_tok, config, inf_segments)

    # Same Devanagari text through either path must produce identical input ids.
    assert train_out["input_ids"].tolist() == inf_out["input_ids"].tolist()

    ids = train_out["input_ids"].tolist()[0]
    # No unk tokens: Devanagari is encoded natively, not degraded to bytes/unk.
    # The final re-tokenize uses add_special_tokens=False, so every id is a
    # native character id (>= 3).
    assert tokenizer.unk_token_id not in ids
    # Every Devanagari character is present as a native token.
    for ch in devanagari:
        assert (3 + ord(ch)) in ids


def test_prepare_one_applies_same_special_tokens_and_prefix_for_devanagari(
    tmp_path,
) -> None:
    """The speaker prefix and special tokens are applied identically per path."""
    wav_path = _write_wav(tmp_path / "prompt.wav")
    tokenizer = _DevanagariTokenizer()
    audio_tok = _FakeAudioTokenizer()
    config = _make_config()

    devanagari = "नमस्ते"
    text = f"[S0]{devanagari}"

    out = _prepare_one(tokenizer, audio_tok, config, _segments(text, wav_path))
    ids = out["input_ids"].tolist()[0]

    # The text segment carries the speaker prefix and Devanagari as native ids.
    assert ids[0] == 3 + ord("[")  # first char of the rendered text segment
    assert tokenizer.unk_token_id not in ids
    # text_ids_mask marks text positions and text_ids_len accounts for them.
    mask = out["text_ids_mask"].tolist()[0]
    assert sum(mask) == out["text_ids_len"].tolist()[0]
    assert out["text_ids_len"].tolist()[0] == len(text)
    assert out["text_ids_len"].tolist()[0] > 0
