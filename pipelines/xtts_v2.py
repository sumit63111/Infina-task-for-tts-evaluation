"""XTTS-v2 (Coqui) pipeline.

Why this model is in the comparison: it is one of the very few open-source
zero-shot cloning models that covers all three target languages (en / ar / hi)
in a single checkpoint, and it exposes a true token-by-token streaming API, so
time-to-first-audio is measured rather than inferred from total wall-clock.

LICENSE NOTE (matters for a commercial deployment, not just for the benchmark):
XTTS-v2 ships under the Coqui Public Model License (CPML), which is
**non-commercial**. It is a legitimate research/benchmark baseline but it is
not something Infinia could ship without a separate license. This is a real
differentiator vs. Apache-2.0 alternatives and is called out in the write-up.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .base import SynthResult, TTSPipeline

# XTTS-v2 is gated behind an interactive CPML consent prompt. Setting this is
# equivalent to accepting the non-commercial license terms; done explicitly so
# the benchmark can run unattended.
os.environ.setdefault("COQUI_TOS_AGREED", "1")


class XTTSv2Pipeline(TTSPipeline):
    name = "xtts_v2"
    # Full XTTS-v2 set is 17 languages; we only declare the ones under test.
    supported_langs = ("en", "ar", "hi")
    streaming = True
    license = "CPML (non-commercial)"

    MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self._api = None
        self._model = None
        self._cond_cache: dict[str, tuple] = {}
        self.sr = 24000
        self.cond_s: float | None = None

    def _load(self) -> None:
        from TTS.api import TTS as CoquiTTS

        self._api = CoquiTTS(self.MODEL_ID).to(self.device)
        self._model = self._api.synthesizer.tts_model
        self.sr = self._api.synthesizer.output_sample_rate or 24000

    def _conditioning(self, ref_wav: str):
        """Speaker latents from the reference clip.

        Cached, and deliberately computed OUTSIDE the latency timer: in a real
        voice agent the speaker is known ahead of the turn, so these latents are
        precomputed once and reused. The one-off cost is reported separately as
        `cond_s` so the number is visible rather than quietly dropped.
        """
        if ref_wav not in self._cond_cache:
            t0 = time.perf_counter()
            self._cond_cache[ref_wav] = self._model.get_conditioning_latents(
                audio_path=[ref_wav]
            )
            self.cond_s = time.perf_counter() - t0
        return self._cond_cache[ref_wav]

    def synth(self, text: str, lang: str, ref_wav: str) -> SynthResult:
        self.load()
        gpt_cond_latent, speaker_embedding = self._conditioning(ref_wav)

        chunks: list[np.ndarray] = []
        ttfa: float | None = None
        t0 = time.perf_counter()
        for i, chunk in enumerate(
            self._model.inference_stream(
                text,
                lang,
                gpt_cond_latent,
                speaker_embedding,
                enable_text_splitting=True,
            )
        ):
            if i == 0:
                ttfa = time.perf_counter() - t0
            chunks.append(chunk.detach().cpu().numpy().astype(np.float32))
        total = time.perf_counter() - t0

        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return SynthResult(
            audio=audio,
            sr=self.sr,
            total_s=total,
            ttfa_s=ttfa,
            meta={
                "n_chunks": len(chunks),
                "cond_s": self.cond_s,
                "mode": "stream",
            },
        )
