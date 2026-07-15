"""Objective metrics for the TTS benchmark.

Everything here is computed from actual generated audio. Nothing is estimated.

  - round-trip WER : Whisper large-v3 transcribes our output, compared to input text
  - speaker cosine : ECAPA-style speaker embedding, generated vs. reference
  - TTFA / RTF     : measured in the pipeline itself (see pipelines/base.py)

Caveats worth knowing (and stated in the write-up rather than buried):
  * Round-trip WER conflates TTS errors with ASR errors. Whisper's own WER on
    Arabic and Hindi is materially worse than on English, so a Hindi round-trip
    WER of ~15% does NOT mean the TTS mangled 15% of words. We therefore also
    transcribe the REFERENCE human clip to get an ASR noise floor, and report
    the delta. That floor is the honest baseline.
  * Resemblyzer's encoder is trained on English speakers. Cross-lingual cosine
    is still informative (timbre transfers) but is a weaker signal for ar/hi.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

# --------------------------------------------------------------------------
# Text normalization for WER
# --------------------------------------------------------------------------

# Arabic diacritics (tashkeel) — Whisper usually omits them; keeping them would
# inflate WER for a difference no listener can hear.
_ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۜ]")
_WS = re.compile(r"\s+")


# !! DO NOT "SIMPLIFY" THIS BACK TO re.sub(r"[^\w\s]", " ", t) !!
# That is the obvious-looking way to strip punctuation and it silently destroys
# every Indic script. Python's `\w` is str.isalnum()-based, and Devanagari vowel
# signs (matras, categories Mn/Mc) are NOT alnum, so `[^\w\s]` deletes them and
# shatters words into fragments:
#     kripaya (कृपया)  ->  "क पय"      # 1 word -> 3 tokens
# Arabic harakat break identically. This bug inflated our Hindi WER to 26-68%
# and made the ASR noise floor meaningless until it was caught by eyeballing the
# normalized strings. Always print normalized text before trusting a WER.
#
# Correct rule: strip only Unicode punctuation (P*) and symbols (S*); keep
# letters (L*), marks (M*), and numbers (N*).
def _strip_punct(t: str) -> str:
    return "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in t
    )

# Digit maps so "45,250" vs "٤٥٢٥٠" vs "45250" don't count as errors.
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_HI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize(text: str, lang: str) -> str:
    """Lowercase, strip punctuation/diacritics, unify digits, collapse spaces."""
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_AR_DIGITS).translate(_HI_DIGITS)
    if lang == "ar":
        t = _ARABIC_DIACRITICS.sub("", t)
        # Normalize alef/ya/ta-marbuta variants — standard MSA WER practice.
        t = re.sub(r"[إأآا]", "ا", t)
        t = re.sub(r"ى", "ي", t)
        t = re.sub(r"ة", "ه", t)
    if lang == "hi":
        # Strip the Devanagari danda; it's punctuation, not a word.
        t = t.replace("।", " ")
    t = t.lower()
    t = _strip_punct(t)
    return _WS.sub(" ", t).strip()


def wer(ref: str, hyp: str, lang: str) -> float:
    """Word error rate via Levenshtein on token sequences. Returns a fraction."""
    r = normalize(ref, lang).split()
    h = normalize(hyp, lang).split()
    if not r:
        return 0.0 if not h else 1.0

    # Classic DP edit distance over words.
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + (rw != hw),  # substitution
            )
        prev = cur
    return prev[len(h)] / len(r)


# --------------------------------------------------------------------------
# ASR (round-trip intelligibility)
# --------------------------------------------------------------------------


class ASR:
    """faster-whisper wrapper. large-v3, int8 on CPU."""

    def __init__(self, model_size: str = "large-v3", device: str = "cpu"):
        from faster_whisper import WhisperModel

        compute = "int8" if device == "cpu" else "float16"
        self.model = WhisperModel(model_size, device=device, compute_type=compute)
        self.model_size = model_size
        self.compute = compute

    def transcribe(self, wav_path: str, lang: str) -> str:
        segments, _ = self.model.transcribe(
            wav_path,
            language=lang,
            beam_size=5,
            vad_filter=False,   # our clips are already tight; VAD can clip onsets
        )
        return " ".join(s.text for s in segments).strip()


# --------------------------------------------------------------------------
# Speaker similarity
# --------------------------------------------------------------------------


class SpeakerEncoder:
    """Resemblyzer GE2E d-vector encoder → cosine similarity."""

    def __init__(self):
        from resemblyzer import VoiceEncoder

        self.encoder = VoiceEncoder("cpu")

    def embed(self, wav_path: str) -> np.ndarray:
        from resemblyzer import preprocess_wav

        wav = preprocess_wav(wav_path)
        return self.encoder.embed_utterance(wav)

    def similarity(self, a_path: str, b_path: str) -> float:
        a, b = self.embed(a_path), self.embed(b_path)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------
# Signal sanity checks — catches "model emitted 3s of silence" style failures
# that a WER/cosine number alone can hide.
# --------------------------------------------------------------------------


def signal_stats(audio: np.ndarray, sr: int) -> dict:
    if len(audio) == 0:
        return {"rms": 0.0, "peak": 0.0, "silence_ratio": 1.0, "clipped": False}
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    win = max(1, int(0.02 * sr))
    frames = audio[: len(audio) // win * win].reshape(-1, win)
    fr = np.sqrt(np.mean(frames**2, axis=1))
    silence_ratio = float(np.mean(fr < 0.01))
    return {
        "rms": round(rms, 5),
        "peak": round(peak, 4),
        "silence_ratio": round(silence_ratio, 3),
        "clipped": bool(peak >= 0.999),
    }
