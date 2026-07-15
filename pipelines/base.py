"""Common interface every TTS pipeline implements.

Keeping one narrow contract here is what lets the benchmark harness treat
XTTS-v2 and Higgs Audio identically, and is what makes a per-language router
a two-line change rather than a rewrite.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SynthResult:
    audio: np.ndarray          # float32 mono, [-1, 1]
    sr: int
    total_s: float             # wall-clock: call -> last sample
    ttfa_s: float | None = None  # wall-clock: call -> first audio chunk (streaming only)
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr

    @property
    def rtf(self) -> float:
        """Real-time factor: generation time / audio length. <1.0 = faster than realtime."""
        d = self.duration_s
        return float("inf") if d == 0 else self.total_s / d


class TTSPipeline(ABC):
    """A loadable, language-aware, cloning TTS engine."""

    name: str = "unnamed"
    supported_langs: tuple[str, ...] = ()
    streaming: bool = False
    license: str = "unknown"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._loaded = False
        self.load_s: float | None = None

    @abstractmethod
    def _load(self) -> None:
        """Pull weights into memory. Called once, lazily, and timed."""

    def load(self) -> None:
        if self._loaded:
            return
        t0 = time.perf_counter()
        self._load()
        self.load_s = time.perf_counter() - t0
        self._loaded = True

    @abstractmethod
    def synth(self, text: str, lang: str, ref_wav: str) -> SynthResult:
        """Clone `ref_wav` and speak `text` in `lang`."""

    def supports(self, lang: str) -> bool:
        return lang in self.supported_langs

    def __repr__(self) -> str:
        return f"<{self.name} device={self.device} langs={','.join(self.supported_langs)}>"
