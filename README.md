# Multilingual Voice AI Pipeline — English / Arabic / Hindi

**Track A (code) + Track C (write-up).** Zero-shot voice cloning TTS benchmarked
across three languages against the metrics in §3 of the brief.

> ### ⚠️ Read this first: every latency number here is CPU-only
>
> The benchmark host has **no GPU** (8-core AMD EPYC 9354P, 31 GB RAM). Every
> TTFA / full-clip / RTF figure in [docs/RESULTS.md](docs/RESULTS.md) is
> therefore a **CPU floor, not a representative serving number**. The §3 targets
> (≤500 ms TTFA, RTF ≤0.5) assume GPU inference and **are not achievable on CPU
> by any model tested here** — that is a finding, not an excuse, and the numbers
> are published unmassaged.
>
> For calibration: on GPU, Higgs Audio v2 has been measured at **~156 ms** time-
> to-first-audio. **That figure is from the author's own separate GPU testing and
> was NOT reproduced on this host** — it is quoted for context only and is kept
> out of every table below, which contain exclusively CPU measurements taken
> here. See [docs/WRITEUP.md](docs/WRITEUP.md) §Latency.

---

## One-paragraph summary

Two open-source zero-shot cloning engines — **XTTS-v2** (Coqui) and **Higgs Audio
v2** (Boson AI, 3B) — were built into one harness and benchmarked on identical
text across English, Arabic (MSA) and Hindi, all cloning a single 14.5 s Hindi
reference clip. Two things came out. **(1) On CPU neither is deployable**: XTTS-v2
runs at RTF 3.3–8.2, Higgs at RTF 35–40, against a §3 target of ≤0.5 — a 10-word
English sentence costs Higgs **121 s** of compute for 3.3 s of audio. **(2) Neither
engine wins on quality across all three languages**: XTTS-v2 is perfect on Arabic
(0.0% WER) where Higgs mangles it and hallucinates (63.6%), while Higgs is clearly
better on Hindi (27.3%, and effectively correct — the residual is Hindi
orthographic variance) where XTTS-v2 genuinely garbles (57.6% ±18.7). Higgs wins
speaker similarity in all three languages (0.886–0.917 vs 0.843–0.893). The
recommendation is therefore a **per-language router — Higgs Audio v2 for English
and Hindi, XTTS-v2 for Arabic — on GPU, with no CPU deployment**. The largest
caveat: **numbers break XTTS-v2 badly** (53.8% EN / 86.4% AR / 58.0% HI on the
folio-and-amounts tier — truncating, looping, or hallucinating dates, differently
on every run), which is the tier closest to the real product; and XTTS-v2's
**CPML licence is non-commercial**, so the best Arabic engine I found is one
Infinia cannot ship. Arabic is an open problem, and I say so.

---

## Repository layout

```
voice_bench/
├── refs/                    reference speaker clip (mono 24k/16k renders)
├── pipelines/
│   ├── base.py              common TTSPipeline interface + SynthResult/RTF
│   ├── xtts_v2.py           XTTS-v2, streaming, en/ar/hi
│   └── higgs_audio.py       Higgs Audio v2, batch, in-context cloning
├── bench/
│   ├── texts.py             test corpus: short / long / hard(names+numbers+code-mix)
│   ├── metrics.py           WER (+ per-language normalization), ASR, speaker cosine
│   ├── run_bench.py         the harness — runs everything, writes results.json
│   ├── make_table.py        results.json -> docs/RESULTS.md
│   └── mos_sheet.py         blind MOS listening sheet w/ hidden human anchor
├── outputs/                 generated audio + results.json
└── docs/                    RESULTS.md, WRITEUP.md, mos_sheet.csv
```

## Setup

**Two virtualenvs are required, and this is not incidental.**
`coqui-tts` requires `transformers>=4.57`; `boson-multimodal` requires
`transformers<4.47`. They **cannot** coexist in one interpreter. The harness
therefore runs each engine in its own process/env — which is also the right
production shape: each engine is its own service behind the router.

### env 1 — XTTS-v2 + evaluation stack

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
.venv/bin/pip install -r voice_bench/requirements.txt
# CPU build of torchcodec — the default wheel is CUDA-linked and will fail with
# `libnvrtc.so.13: cannot open shared object file` on a CPU host:
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torchcodec
```

### env 2 — Higgs Audio v2

```bash
python3 -m venv .venv-higgs
.venv-higgs/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio torchvision
git clone --depth 1 https://github.com/boson-ai/higgs-audio.git /tmp/higgs-src
.venv-higgs/bin/pip install -e /tmp/higgs-src
```

> Install Higgs from the **git clone**, not from PyPI. The published
> `boson-multimodal==0.1.1` wheel omits the `serve` and `audio_processing`
> subpackages entirely (`ModuleNotFoundError: No module named
> 'boson_multimodal.serve'`).

## Reproduce

Run these **one at a time on an otherwise idle box** (see the warning below).

```bash
cd voice_bench

# 1. XTTS-v2 — short tier, 3 trials (sampling is stochastic; 1 run is an anecdote)
COQUI_TOS_AGREED=1 OMP_NUM_THREADS=8 ../.venv/bin/python -m bench.run_bench \
    --pipelines xtts_v2 --langs en ar hi --tiers short --trials 3 \
    --out results_xtts_short.json

# 2. XTTS-v2 — long + hard tiers
COQUI_TOS_AGREED=1 OMP_NUM_THREADS=8 ../.venv/bin/python -m bench.run_bench \
    --pipelines xtts_v2 --langs en ar hi --tiers long hard \
    --out results_xtts_longhard.json

# 3. Higgs Audio v2 — separate env, generate-only (its env can't host the eval
#    stack without breaking the transformers<4.47 pin), then score from env 1.
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 ../.venv-higgs/bin/python -m bench.run_bench \
    --pipelines higgs --langs en ar hi --tiers short --no-eval \
    --out results_higgs_short.json
../.venv/bin/python -m bench.score_wavs outputs/results_higgs_short.json

# 4. Render the table + build the blind listening sheet
../.venv/bin/python -m bench.make_table      # merges every outputs/results*.json
../.venv/bin/python -m bench.mos_sheet
```

> ### ⚠️ Run these serially, on an idle machine
> An early run of this suite was contaminated by a concurrent model download and
> reported **TTFA 31.9 s / RTF 13.1** for a condition that measures **2.59 s / RTF
> 3.70** idle — a ~7–12× error. A later run was corrupted again by two benchmark
> processes racing each other. Both were discarded and re-run. **CPU benchmarks are
> only as valid as the box is quiet**, and these errors are large enough to invert
> conclusions.

## Metrics

| Metric | How it's measured | §3 target |
|---|---|---|
| Naturalness (MOS) | human raters, blind sheet + hidden human anchor | ≥4.0 |
| Speaker similarity | Resemblyzer GE2E d-vector cosine, generated vs. reference | ≥0.75 |
| Latency to first audio | `inference_stream` first chunk (XTTS); full clip (Higgs, batch) | ≤500 ms / ≤2 s |
| RTF | generation wall-clock ÷ audio duration | ≤0.5 |
| Intelligibility | round-trip WER via faster-whisper large-v3 | ≤10% |

**Round-trip WER has a floor, and two traps.**

1. **The floor.** Whisper mis-scores the *real human reference clip* at **24.0%
   WER** on code-mixed Hindi — it transliterates English loanwords into Devanagari
   (`अकाउंट`) where the source is Latin (`account`). Right words, wrong script. So
   the ≤10% target is **unreachable for code-mixed Hindi even for a perfect
   synthesizer**, and Hindi WER must be read against 24%, not zero.
2. **Orthography ≠ error.** Higgs's Hindi scores 27.3% almost entirely on the
   standard `िए ↔ िये` alternation (`खोलिए`/`खोलिये`) — the same words. It is
   effectively correct.
3. **A bug I shipped and fixed.** The first `normalize()` used
   `re.sub(r"[^\w\s]", " ", t)`, which **deletes Devanagari matras and Arabic
   harakat** (they're combining marks, not `\w`), shattering `कृपया` into
   `क पय`. Every Indic/Arabic WER before the fix was computed on mutilated text.
   `bench/rescore.py` recomputes from the stored transcripts without regenerating
   audio.

Full discussion in [docs/WRITEUP.md](docs/WRITEUP.md).

## Licensing / consent

- **XTTS-v2:** Coqui Public Model License — **non-commercial**. Fine for this
  benchmark; a blocker for shipping.
- **Higgs Audio v2:** repository code is Apache-2.0. Verify the model-weights
  card separately before commercial use.
- **Reference voice:** `cloning.wav` is used with the speaker's consent for
  this evaluation. No third-party voice was cloned.
- **Closed tools:** none used for speech generation. All generation is
  open-source and local; evaluation (Whisper, Resemblyzer) is likewise local and
  open-source.
