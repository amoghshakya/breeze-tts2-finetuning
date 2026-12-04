#!/usr/bin/env python
"""Gradio UI for Breeze TTS 2 inference. Runs locally or on Google Colab."""

from __future__ import annotations

import argparse
import math
import tempfile
from dataclasses import replace
from pathlib import Path

import gradio as gr
import soundfile as sf

from breeze_infer.runtime import (
    load_runtime,
    resolve_device,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.templates import get_template, prepare_inputs
from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
from models.warmup_profile import load_warmup_profile

REPO_ROOT = Path(__file__).resolve().parent
FAST_CONFIG = REPO_ROOT / "configs" / "fast.json"
DEFAULT_CFG_SCALE = 1.0
MAX_NEW_TOKENS = 1500
MAX_SEQ_LEN = 2048
REPETITION_PENALTY = 1.1


class BreezeTTS:
    """Wrapper around the inference runtime for Gradio."""

    def __init__(self):
        self.runtime = None
        self.tokenizer = None
        self.model = None
        self.audio_tokenizer = None
        self.current_model_path = None
        self.current_adapter_path = None

    def load_model(
        self,
        model_path: str,
        adapter_path: str | None = None,
        base_revision: str | None = None,
        fast_all: bool = False,
        fast_text_encoder: bool = False,
        fast_backbone_prefill: bool = False,
        fast_backbone_decode: bool = False,
        fast_depth_decoder: bool = False,
        fast_codec: bool = False,
    ) -> str:
        model_path = Path(model_path).expanduser()
        if not model_path.exists():
            return f"❌ Model not found: {model_path}"

        adapter = Path(adapter_path).expanduser() if adapter_path else None
        if adapter and not adapter.exists():
            return f"❌ Adapter not found: {adapter}"

        if (
            self.runtime is not None
            and self.current_model_path == model_path
            and self.current_adapter_path == adapter
        ):
            return "✅ Model already loaded"

        try:
            self.tokenizer, self.model, self.audio_tokenizer = load_runtime(
                model_path,
                device=resolve_device(),
                attn_implementation="eager",
                adapter_root=adapter,
                base_revision=base_revision,
            )
            update_generation_config_for_breeze(self.model)

            config = FastStreamingConfig(
                max_new_tokens=MAX_NEW_TOKENS,
                max_seq_len=MAX_SEQ_LEN,
                fast_all=fast_all,
                fast_text_encoder=fast_text_encoder,
                fast_backbone_prefill=fast_backbone_prefill,
                fast_backbone_decode=fast_backbone_decode,
                fast_depth_decoder=fast_depth_decoder,
                fast_codec=fast_codec,
                repetition_penalty=REPETITION_PENALTY,
            )
            self.runtime = FastBreezeStreamingRuntime(
                self.model, self.audio_tokenizer, config, tokenizer=self.tokenizer
            )

            if self.runtime.fast_enabled:
                profile = load_warmup_profile(FAST_CONFIG)
                profile = replace(profile, codec_chunk_frames=self.runtime.codec_chunk_frames)
                manifest = self.runtime.warmup_from_profile(profile)
                warmup_msg = f" | Fast warmup: {manifest['total_elapsed_ms']:.2f} ms"
            else:
                warmup_msg = ""

            self.current_model_path = model_path
            self.current_adapter_path = adapter
            device = str(resolve_device())
            adapter_msg = f" + adapter ({adapter.name})" if adapter else ""
            return f"✅ Model loaded on {device}{adapter_msg}{warmup_msg}"

        except Exception as e:
            return f"❌ Failed to load model: {e}"

    def generate(
        self,
        text: str,
        instruction: str,
        ref_audio,
        ref_text: str,
        cfg_scale: float,
        seed: int,
    ) -> tuple[str | None, str]:
        if self.runtime is None:
            return None, "❌ No model loaded. Load a model first."

        if not text or not text.strip():
            return None, "❌ Text is required"

        has_ref_audio = ref_audio is not None
        has_ref_text = bool(ref_text and ref_text.strip())
        if has_ref_audio != has_ref_text:
            return None, "❌ Reference audio and reference text must be provided together"

        if not math.isfinite(cfg_scale) or cfg_scale <= 0:
            return None, "❌ CFG scale must be > 0"

        try:
            request = {
                "id": "gradio-request",
                "text": text.strip(),
                "instruction": instruction.strip() if instruction else "Speak clearly and naturally.",
                "speaker": "S0",
            }
            template_name = "tts_instruction"

            if has_ref_audio:
                request["ref_audio_path"] = ref_audio
                request["ref_text"] = ref_text.strip()
                template_name = "ref_edit_tata"

            set_all_seeds(seed)
            inputs = prepare_inputs(
                self.tokenizer,
                self.audio_tokenizer,
                self.model,
                [request],
                get_template(template_name),
                guidance_scale=cfg_scale,
                guidance_scale_ref=None,
                guidance_scale_ins=None,
            )

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                output_path = Path(tmp.name)

            with sf.SoundFile(
                output_path,
                mode="w",
                samplerate=self.runtime.sample_rate,
                channels=1,
                subtype="PCM_16",
            ) as output_file:
                for chunk in self.runtime.iter_audio_chunks(inputs, request_id="gradio-request"):
                    output_file.write(chunk.audio)

            return str(output_path), f"✅ Generated: {output_path.name}"

        except Exception as e:
            return None, f"❌ Generation failed: {e}"


tts = BreezeTTS()


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Breeze TTS 2", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎙️ Breeze TTS 2 Inference")
        gr.Markdown("Generate speech from text. Supports instruction-based TTS and voice cloning.")

        with gr.Accordion("📦 Model Loading", open=True):
            with gr.Row():
                model_path = gr.Textbox(label="Model Path", placeholder="/path/to/model", value="", scale=3)
                adapter_path = gr.Textbox(label="Adapter Path (optional)", placeholder="/path/to/adapter", value="", scale=3)
                base_revision = gr.Textbox(label="Base Revision (required with adapter)", placeholder="commit hash from adapter manifest", value="", scale=2)
            with gr.Row():
                fast_all = gr.Checkbox(label="Fast All", value=False)
                fast_text_encoder = gr.Checkbox(label="Fast Text Encoder", value=False)
                fast_backbone_prefill = gr.Checkbox(label="Fast Backbone Prefill", value=False)
                fast_backbone_decode = gr.Checkbox(label="Fast Backbone Decode", value=False)
                fast_depth_decoder = gr.Checkbox(label="Fast Depth Decoder", value=False)
                fast_codec = gr.Checkbox(label="Fast Codec", value=False)
            load_btn = gr.Button("Load Model", variant="primary")
            load_status = gr.Textbox(label="Status", interactive=False)

        with gr.Tabs():
            with gr.TabItem("📝 Instruction TTS"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text_input = gr.Textbox(label="Text to Synthesize", placeholder="Enter text here...", lines=4)
                        instruction_input = gr.Textbox(label="Style Instruction", placeholder="Speak clearly and naturally.", value="Speak clearly and naturally.", lines=2)
                        with gr.Row():
                            cfg_scale = gr.Slider(label="CFG Scale", minimum=0.1, maximum=5.0, value=DEFAULT_CFG_SCALE, step=0.1)
                            seed = gr.Number(label="Seed", value=42, precision=0)
                        gen_btn = gr.Button("Generate", variant="primary")
                        gen_status = gr.Textbox(label="Status", interactive=False)
                    with gr.Column(scale=1):
                        audio_output = gr.Audio(label="Output", type="filepath")

            with gr.TabItem("🎭 Voice Cloning"):
                gr.Markdown("**Clone only** — reference audio + transcript (no instruction)")
                with gr.Row():
                    with gr.Column(scale=2):
                        clone_text = gr.Textbox(label="Text to Synthesize", placeholder="Enter text for the cloned voice...", lines=4)
                        ref_audio = gr.Audio(label="Reference Audio", type="filepath")
                        ref_text = gr.Textbox(label="Reference Transcript", placeholder="Transcript of the reference audio", lines=2)
                        with gr.Row():
                            clone_cfg = gr.Slider(label="CFG Scale", minimum=0.1, maximum=5.0, value=DEFAULT_CFG_SCALE, step=0.1)
                            clone_seed = gr.Number(label="Seed", value=42, precision=0)
                        clone_btn = gr.Button("Generate", variant="primary")
                        clone_status = gr.Textbox(label="Status", interactive=False)
                    with gr.Column(scale=1):
                        clone_output = gr.Audio(label="Output", type="filepath")

            with gr.TabItem("🎯 Voice Direction"):
                gr.Markdown("**Reference voice + instruction** — guide the cloned voice with style instructions")
                with gr.Row():
                    with gr.Column(scale=2):
                        direct_text = gr.Textbox(label="Text to Synthesize", placeholder="Enter text...", lines=4)
                        direct_ref_audio = gr.Audio(label="Reference Audio", type="filepath")
                        direct_ref_text = gr.Textbox(label="Reference Transcript", placeholder="Transcript of the reference audio", lines=2)
                        direct_instruction = gr.Textbox(label="Style Instruction", placeholder="Speak in a cheerful, energetic tone.", value="Speak clearly and naturally.", lines=2)
                        with gr.Row():
                            direct_cfg = gr.Slider(label="CFG Scale", minimum=0.1, maximum=5.0, value=DEFAULT_CFG_SCALE, step=0.1)
                            direct_seed = gr.Number(label="Seed", value=42, precision=0)
                        direct_btn = gr.Button("Generate", variant="primary")
                        direct_status = gr.Textbox(label="Status", interactive=False)
                    with gr.Column(scale=1):
                        direct_output = gr.Audio(label="Output", type="filepath")

        load_btn.click(
            fn=tts.load_model,
            inputs=[model_path, adapter_path, base_revision, fast_all, fast_text_encoder, fast_backbone_prefill, fast_backbone_decode, fast_depth_decoder, fast_codec],
            outputs=load_status,
        )

        gen_btn.click(
            fn=tts.generate,
            inputs=[text_input, instruction_input, gr.State(None), gr.State(""), cfg_scale, seed],
            outputs=[audio_output, gen_status],
        )

        clone_btn.click(
            fn=tts.generate,
            inputs=[clone_text, gr.State(""), ref_audio, ref_text, clone_cfg, clone_seed],
            outputs=[clone_output, clone_status],
        )

        direct_btn.click(
            fn=tts.generate,
            inputs=[direct_text, direct_instruction, direct_ref_audio, direct_ref_text, direct_cfg, direct_seed],
            outputs=[direct_output, direct_status],
        )

        gr.Examples(
            examples=[
                ["Hello, this is a test of Breeze TTS 2.", "Speak in a friendly and warm tone."],
                ["The quick brown fox jumps over the lazy dog.", "Speak clearly with good diction."],
            ],
            inputs=[text_input, instruction_input],
            label="Example prompts",
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio UI for Breeze TTS 2")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link (for Colab)")
    parser.add_argument("--preload-model", type=Path, help="Preload model at startup")
    parser.add_argument("--preload-adapter", type=Path, help="Preload adapter at startup")
    parser.add_argument("--base-revision", help="Base revision for preloaded adapter")
    args = parser.parse_args()

    demo = build_ui()

    if args.preload_model:
        msg = tts.load_model(
            str(args.preload_model),
            str(args.preload_adapter) if args.preload_adapter else None,
            args.base_revision,
        )
        print(f"Preload: {msg}")

    print(f"Starting Gradio on {args.host}:{args.port} (share={args.share})")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()