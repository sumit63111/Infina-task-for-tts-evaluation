"""Higgs Audio v2 (Boson AI) pipeline.

Model: bosonai/higgs-audio-v2-generation-3B-base + bosonai/higgs-audio-v2-tokenizer

Why it's here: it's the strongest-sounding open-source zero-shot cloner we
tested, and unlike XTTS-v2 it is an LLM-style audio model (3B) that does
in-context voice cloning from a (reference_text, reference_audio) pair rather
than from a speaker-embedding bottleneck. That tends to preserve prosody and
speaker identity noticeably better.

!! IMPORTANT ENVIRONMENT NOTE !!
This pipeline CANNOT share a virtualenv with xtts_v2:
    boson-multimodal requires  transformers <4.47
    coqui-tts        requires  transformers >=4.57
They are mutually exclusive. This repo therefore uses two venvs
(.venv for XTTS, .venv-higgs for Higgs) and the harness runs them in separate
processes. In production this is an argument for running each engine as its own
service behind the router, which you'd want anyway for independent scaling.
"""

from __future__ import annotations

import time

import numpy as np

from .base import SynthResult, TTSPipeline

MODEL_PATH = "bosonai/higgs-audio-v2-generation-3B-base"
AUDIO_TOKENIZER_PATH = "bosonai/higgs-audio-v2-tokenizer"

# !! DO NOT UNPIN THIS WITHOUT READING THIS COMMENT !!
# On 2026-04-04 the model repo landed commit 0ff487710d ("trfms-support"), which
# rewrote config.json from the boson_multimodal layout:
#     {"model_type": "higgs_audio", "architectures": ["HiggsAudioModel"],
#      "text_config": {"vocab_size": 128256, ...}}
# to the transformers-native layout:
#     {"model_type": "higgs_audio_v2",
#      "architectures": ["HiggsAudioV2ForConditionalGeneration"],
#      "vocab_size": 128256, ...}   # flat, no text_config
#
# boson_multimodal reads `config.text_config.vocab_size`. Against the new config
# that key is missing, so HiggsAudioConfig silently falls back to a DEFAULT
# LlamaConfig (vocab_size=32000). pad_token_id=128001 then exceeds the embedding
# table and you get the very unhelpful:
#     AssertionError: Padding_idx must be within num_embeddings
# Pinning to the last pre-migration commit is what makes this loader work today.
MODEL_REVISION = "10840182ca"  # 2025-07-28, last commit before trfms-support

# The audio tokenizer repo was migrated the SAME day (commit 7c56ba8cc3fc,
# "trfms-support (#4)", 2026-04-04) and needs the same treatment. Against the
# post-migration config you get:
#     TypeError: HiggsAudioTokenizer.__init__() got an unexpected keyword
#                argument 'acoustic_model_config'
# Later commits (2026-05-31) additionally deleted `model.pth`, which is the
# checkpoint file this code path actually loads. So this pin is load-bearing
# twice over.
AUDIO_TOKENIZER_REVISION = "9d4988fbd4ad"  # 2025-07-22, last pre-migration commit

# Higgs clones in-context: it needs the transcript of the reference clip so it
# can align text->voice. This is the real transcript of ShivangeeFast.wav.
REF_TRANSCRIPT = (
    "NJ E-Wealth या NJ E-Wealth MF account में अपना account open करने के लिए पहले "
    "transact पर जाइए, फिर mutual funds, फिर purchase या buy या SIP पर जाकर के आप "
    "वहां से scheme select कर सकते हैं और उसके आगे का process मैं आपको आगे बताती हूँ।"
)

SYSTEM_PROMPT = (
    "Generate audio following instruction.\n\n"
    "<|scene_desc_start|>\nAudio is recorded from a quiet indoor room.\n<|scene_desc_end|>"
)


class HiggsAudioPipeline(TTSPipeline):
    name = "higgs_audio_v2"
    supported_langs = ("en", "ar", "hi")
    streaming = False  # serve engine returns the full waveform in one call
    license = "see model card (bosonai) — verify before commercial use"

    def __init__(self, device: str = "cpu", max_new_tokens: int = 2048,
                 kv_cache_lengths: list[int] | None = None):
        super().__init__(device)
        self._engine = None
        self.max_new_tokens = max_new_tokens
        self.sr = 24000
        # The engine preallocates a StaticCache per entry. Its default
        # [1024, 4096, 8192] on top of a 12 GB fp32 model exhausts a 31 GB box
        # (process died during cache construction, no traceback). One 1024-token
        # cache is enough for the utterance lengths under test.
        self.kv_cache_lengths = kv_cache_lengths or [1024]

    def _load(self) -> None:
        import os

        # The Xet transfer backend stalls hard on this repo: the shard downloads
        # freeze at a fixed byte count (observed: 320M/1024M/559M, unchanged over
        # minutes, process idle at ~7% CPU and never erroring). Forcing the plain
        # HTTP backend pulled the same shards at >5 GB/min. Set before any
        # huggingface_hub import touches the transfer layer.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

        import torch
        from huggingface_hub import snapshot_download
        from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine

        # The engine takes no `revision` kwarg, so materialize the pinned commits
        # locally and hand it paths. See MODEL_REVISION notes above.
        model_dir = snapshot_download(MODEL_PATH, revision=MODEL_REVISION, max_workers=4)
        tok_dir = snapshot_download(
            AUDIO_TOKENIZER_PATH, revision=AUDIO_TOKENIZER_REVISION, max_workers=4
        )

        # bf16 on CPU is emulated and slow; fp32 is the honest CPU config.
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        # Tokenizer comes from the same pinned snapshot, not from `main` — mixing
        # a pinned checkpoint with a floating tokenizer is how you get silent
        # token-id drift.
        self._engine = HiggsAudioServeEngine(
            model_dir,
            tok_dir,
            tokenizer_name_or_path=model_dir,
            device=self.device,
            torch_dtype=dtype,
            kv_cache_lengths=self.kv_cache_lengths,
        )

    def synth(self, text: str, lang: str, ref_wav: str) -> SynthResult:
        self.load()
        from boson_multimodal.data_types import AudioContent, ChatMLSample, Message

        # In-context cloning: show it the reference transcript + reference audio,
        # then ask for the new line. The model continues "as" that speaker.
        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=REF_TRANSCRIPT),
            Message(role="assistant", content=AudioContent(audio_url=ref_wav)),
            Message(role="user", content=text),
        ]

        t0 = time.perf_counter()
        out = self._engine.generate(
            chat_ml_sample=ChatMLSample(messages=messages),
            max_new_tokens=self.max_new_tokens,
            temperature=0.3,
            top_p=0.95,
            top_k=50,
            stop_strings=["<|end_of_text|>", "<|eot_id|>"],
        )
        total = time.perf_counter() - t0

        audio = np.asarray(out.audio, dtype=np.float32).squeeze()
        sr = int(getattr(out, "sampling_rate", self.sr) or self.sr)
        return SynthResult(
            audio=audio,
            sr=sr,
            total_s=total,
            # Non-streaming: first audio IS the full clip. Reporting total_s here
            # rather than a fake sub-second TTFA. The streaming variant exists
            # upstream (HiggsAudioStreamer) but is not wired up in this run.
            ttfa_s=None,
            meta={"mode": "batch", "dtype": str(self.device), "max_new_tokens": self.max_new_tokens},
        )
