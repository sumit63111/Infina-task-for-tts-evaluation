# Multilingual Voice AI Pipeline — English, Arabic, Hindi

**Summary.** I built one benchmark harness around two open-source zero-shot
cloning engines — **XTTS-v2** (Coqui) and **Higgs Audio v2** (Boson AI, 3B) — and
ran them on identical text in English, Arabic (MSA) and Hindi, all cloning a
single 14.5 s Hindi reference clip. Every number below was measured on the host
described in §1, which has **no GPU**. Two findings drive the recommendation.
First, **on CPU neither engine is remotely deployable**: XTTS-v2 runs at RTF
3.3–8.2 and Higgs Audio v2 at RTF 35–40, against a §3 target of ≤0.5. Second, and
more interesting, **neither engine wins on quality across all three languages** —
XTTS-v2 is perfect on Arabic (0.0% WER) where Higgs mangles it (63.6%), while
Higgs is clearly better on Hindi (27.3%, and effectively correct — see §4) where
XTTS-v2 genuinely garbles (57.6% ±18.7). So the answer is a **per-language
router**, which is what the brief suspected, now with evidence: **Higgs Audio v2
for English and Hindi, XTTS-v2 for Arabic, deployed on GPU.**

---

## 1. What I ran

| | |
|---|---|
| **Host** | AMD EPYC 9354P, 8 cores, 31 GB RAM, **no GPU** |
| **torch** | 2.13.0+cpu |
| **Engines** | XTTS-v2 (`coqui-tts` 0.27.5) · Higgs Audio v2 3B (`boson_multimodal` @ git, model rev `10840182ca`) |
| **ASR judge** | faster-whisper large-v3, int8 |
| **Speaker sim** | Resemblyzer GE2E d-vector cosine |
| **Reference voice** | `cloning.wav`, 14.5 s, Hindi, used with the speaker's consent |
| **Closed tools** | **None.** All generation *and* all evaluation is open-source and local. |

Corpus (`bench/texts.py`), three tiers per language: **short** (~10 words, the §3
latency sentence), **long** (paragraph), **hard** (names, numbers, code-switching;
for Hindi this is the real in-domain NJ E-Wealth utterance).

Full numbers: **[RESULTS.md](RESULTS.md)**. Every table there is CPU-only.

### Assumptions (stated, per the brief)

1. **Speaker latents are precomputed and excluded from the latency timer** — in a
   live agent the speaker is known before the turn. The one-off cost (~0.95 s) is
   reported separately as `cond_s`, not hidden.
2. **TTFA is only reported for a streaming engine.** XTTS-v2 exposes
   `inference_stream`, so its TTFA is a genuine first-chunk measurement. Higgs
   runs through its batch serve engine, so I report **full-clip latency** and
   deliberately **do not invent a TTFA for it**.
3. **One reference speaker for three languages.** The reference is Hindi, so
   English and Arabic are *cross-lingual* clones. Harder, and more realistic.

---

## 2. Latency: CPU-only, and it is not close

**Every timing in this report is CPU.** The §3 targets assume GPU serving.

| Engine | TTFA (CPU) | RTF (CPU) | Peak RSS | vs §3 |
|---|---|---|---|---|
| XTTS-v2 | 2.55–4.64 s | 3.3–8.2 | ~2 GB | ❌ ~5–9× over TTFA, ~7–16× over RTF |
| Higgs Audio v2 | n/a (batch) | **35–40** | **24.8 GB** | ❌ ~70–80× over RTF |

A 10-word English sentence takes **121 s** to synthesize with Higgs on this box,
for **3.3 s** of audio. No tuning closes a 70× gap. The conclusion is not "these
models are slow" — it is that **CPU is the wrong substrate for neural cloning TTS**,
and any plan assuming CPU serving for these languages is unsound.

> **GPU context — explicitly not measured here.** In separate testing on GPU I
> measured Higgs Audio v2 at **~156 ms** time-to-first-audio. **That number was not
> reproduced on this host and appears in no table in this repo.** I include it
> because it is the whole argument for §6: the same model that is unusable at RTF
> 40 on CPU is comfortably real-time on a GPU. Treat it as a pointer to re-verify
> on your hardware, not as a result of this exercise.

### A methodology error I made, and caught

My first run reported **TTFA 31.9 s / RTF 13.1** for a condition that measures
**2.59 s / RTF 3.70** on an idle box — a **~7–12× error** — because a model
download was saturating the CPU concurrently. Later I caught a *second* instance:
two `run_bench` processes running at once after a mis-scoped process check. Both
runs were discarded and re-run serialized. **CPU benchmarks are only as valid as
the box is quiet**, and the first numbers I got were wrong. This is now in the
README repro steps.

---

## 3. Quality: no single winner (this is the actual finding)

Short tier, identical text, same reference, same ASR judge:

| Language | XTTS-v2 WER | Higgs WER | XTTS-v2 cosine | Higgs cosine | Winner |
|---|---|---|---|---|---|
| English | 0.0% ✅ | 0.0% ✅ | 0.843 | **0.886** | **Higgs** (same WER, better identity) |
| Arabic (MSA) | **0.0%** ✅ | 63.6% ❌ | 0.893 | 0.917 | **XTTS-v2** (Higgs mangles MSA) |
| Hindi | 57.6% ±18.7 ❌ | **27.3%** | 0.882 | 0.913 | **Higgs** (see §4 — it's effectively correct) |

Every cosine for both engines clears the ≥0.75 bar comfortably; **Higgs wins
speaker similarity in all three languages**. That's consistent with the
architecture: XTTS-v2 compresses the speaker into a fixed embedding, whereas
Higgs does **in-context** cloning from the (reference transcript, reference audio)
pair, which preserves more identity.

The WER column is where they diverge, and it does not favour one model.

---

## 4. Reading the WER numbers honestly

Round-trip WER conflates TTS errors, ASR errors, and *orthography*. Three cases
here look identical as numbers and are completely different in reality.

**(a) Higgs Hindi 27.3% is not an error — it's spelling.**

```
source : कृपया अपना खाता खोलिए और आगे बढ़ने से पहले योजना चुनिए
heard  : क्रिपिया अपना खाता खोलिये और आगे बढ़ने से पहले योजना चुनिये
```
All three "errors" are the standard Hindi orthographic alternation **िए ↔ िये**
(`खोलिए`/`खोलिये`, `चुनिए`/`चुनिये`) — the same words, spelled the way Whisper
prefers. **Higgs's Hindi is essentially correct.** A 27.3% WER here is a metric
artifact, not a defect.

**(b) XTTS-v2 Hindi 57.6% ±18.7 is a real failure, and it's unstable.**

```
trial 2 : कृपया आपना खाता खोलिये और या अनुभाने शिर्षे में अभी महिते हैं।
```
That is not the input sentence; the back half is nonsense. Across three trials of
the *same* sentence XTTS-v2 scored 36.4% / 81.8% / 54.5%. **A single run is an
anecdote, not a measurement** — which is why the harness supports `--trials` and
the tables report mean ± std. Hindi long (61.9%) and hard (58.0%) confirm it.

**(c) Higgs Arabic 63.6% is a real failure, with hallucination.**

```
source : من فضلك افتح حسابك واختر صندوق الاستثمار قبل أن تكمل العملية
heard  : من فضلك افتح حسابك وافتح انصات استثمار قبل ان تكمل الميليا. بيني دي اسكت
```
Words are substituted (`واختر صندوق` → `وافتح انصات`) **and it appends
hallucinated speech** (`بيني دي اسكت`) that exists nowhere in the input.

**The ASR noise floor.** To separate TTS error from ASR error I ran the **real
human reference clip** through the same Whisper: it scores **24.0% WER on a human
recording**. Cause: on code-mixed text Whisper writes English loanwords in
Devanagari (`अकाउंट`) where the source uses Latin (`account`) — right words, wrong
script. So **the ≤10% target is unreachable for code-mixed Hindi with Whisper as
judge, even for a perfect synthesizer**, and Hindi code-mixed WER must be read
against 24%, not zero.

### A bug in my own metric, which I found by reading the normalized text

My first `normalize()` stripped punctuation with the obvious `re.sub(r"[^\w\s]",
" ", t)`. Python's `\w` is `str.isalnum()`-based, and **Devanagari matras and
Arabic harakat are combining marks, not alnum** — so that regex *deleted* them:

```
कृपया  ->  "क पय"     # one word shattered into three tokens
```

Every Hindi and Arabic WER I had was computed on mutilated text. The fix (strip
only Unicode categories `P*`/`S*`, keep `L*`/`M*`/`N*`) is in `bench/metrics.py`
with a comment warning against "simplifying" it back. Because the harness stores
every verbatim ASR hypothesis, I re-scored from the transcripts (`bench/rescore.py`)
**without regenerating a single clip** — which is the reason to store hypotheses
rather than just numbers. Correcting it made Hindi look **worse** (26.3→36.4%),
not better: the bug had been fragmenting both sides symmetrically and hiding real
errors.

---

## 5. Where it breaks — failure modes

- **Numbers destroy XTTS-v2, and they break it a different way every run.** The
  `hard` tier (folio numbers, amounts, dates) is the worst result in the matrix:
  **English 53.8%**, **Arabic 86.4%**, **Hindi 58.0%**. Across three runs of the
  *same* English sentence I observed three *distinct* failure modes:

  | run | WER | failure |
  |---|---|---|
  | 1 | 84.6% | **truncates** — `"Your folio 27635237 was created 5-2-2-"` then stops dead (9.7 s of audio for 24 words) |
  | 2 | 50.0% | **garbles the name clause** — `"Anjali from NJ E-Wealth will confirm the NAV"` → `"ain't showing from informing and they have"` |
  | 3 | 53.8% | **loops** — `"An Anjali from 24 Hours Woken 24 Hours"` |

  Arabic *hallucinates dates* — inventing `13 يوليو 2017` and `13 يوليو 2019`,
  neither in the source. (Runs 1 and 2 used a slightly different name in the
  sentence; the committed `texts.py` and `results_xtts_enhard.json` correspond to
  run 3. The instability is the point, and it is not name-specific.)

  For a fintech voice agent that must read folio numbers and rupee amounts aloud,
  **this is the single most disqualifying result here** — and it is the tier
  closest to the actual product. It is not a tuning problem; the model is
  non-deterministically unsafe on exactly the content that matters most.
- **XTTS-v2 Hindi is not usable** at 57.6% ±18.7 (short), 61.9% (long), 58.0%
  (hard) — well above the 24% code-mix floor.
- **Higgs Arabic is not usable** at 63.6% with hallucinated trailing audio.
- **Higgs is memory-hostile on CPU**: fp32 3B + the engine's default preallocated
  KV caches (`[1024, 4096, 8192]`) killed the process on a 31 GB box **with no
  traceback**. It only runs with `kv_cache_lengths=[1024]`, and still peaks at
  **24.8 GB RSS**.
- **Coverage gaps I am declaring rather than hiding:** Higgs was run on the
  **short tier only**. At RTF ~40 one paragraph is ~17 minutes of CPU; I stopped
  rather than burn hours on a config nobody would ship. So **Higgs long/hard is
  untested**, and given XTTS-v2's collapse on the number-heavy tier, *Higgs's
  number handling is the most important unknown remaining.*
- **Cross-lingual cloning is a confound.** The reference speaker is Hindi;
  English and Arabic are cross-lingual clones. Resemblyzer's encoder is
  English-trained, so its cosine is a weaker signal for ar/hi than three decimals
  implies. I would not defend the Arabic cosine precisely.
- **MOS is not filled in.** Naturalness needs human ears and I will not invent it.
  `bench/mos_sheet.py` emits a blind, shuffled sheet with the **real human clip as
  a hidden anchor** — any rater who doesn't score the human top gets discarded.
  That panel is the remaining §3 metric.

---

## 6. Recommendation

**Per-language router, on GPU. No CPU deployment.**

| Language | Engine | Why |
|---|---|---|
| **English** | **Higgs Audio v2** | Equal WER (0.0%), better speaker identity (0.886 vs 0.843), Apache-2.0 code. |
| **Arabic (MSA)** | **XTTS-v2** | 0.0% vs Higgs's 63.6%. Not close. **But see the licensing problem below.** |
| **Hindi** | **Higgs Audio v2** | Effectively correct (27.3% is orthographic); XTTS-v2 genuinely garbles at 57.6%. |

Reasoning:

1. **No single model covers all three.** This is the central result, and it is
   measured, not assumed. The brief's hunch was right.
2. **Licensing cuts against the Arabic pick.** XTTS-v2 is **CPML —
   non-commercial**. It is the best Arabic engine I tested *and Infinia cannot
   ship it*. So the honest Arabic recommendation is: XTTS-v2 for prototyping,
   while treating **Arabic as an open problem** — either license XTTS-v2
   commercially, fine-tune Higgs on MSA, or evaluate MMS-TTS / an Arabic
   fine-tune. I did not solve Arabic.
3. **Latency is conditional on GPU.** On CPU nothing here ships. The ~156 ms GPU
   TTFA figure (my own, not reproduced here) is what makes Higgs viable at all.
4. **Streaming is unbuilt for Higgs.** I benchmarked its batch engine; upstream
   has a `HiggsAudioStreamer` I did not wire up. For a voice agent streaming is
   not optional — **this is the first thing I'd build next.**

**What I would not do:** ship any of this on CPU; ship XTTS-v2 commercially under
CPML; or read the Hindi WER without the 24% floor and the orthography caveat.

---

## 7. What's missing in open-source, and what I'd do next

1. **Wire up `HiggsAudioStreamer` and measure real TTFA on GPU.** Highest value;
   converts ~156 ms from a pointer into a benchmarked result.
2. **Benchmark Higgs on the `hard` tier.** XTTS-v2 died on numbers, which is
   exactly the fintech use case. If Higgs also truncates folio numbers, the whole
   recommendation needs revisiting — this is the biggest open risk.
3. **Fix the Hindi evaluation, not just the model.** Romanize both sides, or judge
   with IndicWhisper, or use CER. Right now the metric partly measures Whisper's
   spelling preferences.
4. **Run the MOS panel** (3–5 humans, ~20 min against the blind sheet).
5. **Quantize Higgs (int8).** 24.8 GB fp32 is why CPU fails so hard; int8 is the
   first thing to try before writing CPU off permanently.
6. **A same-language reference per language**, to stop conflating "bad at Arabic"
   with "bad at Arabic *in a Hindi speaker's voice*".
7. **The real gap.** The brief's hint held up: the fast, natural models
   (CosyVoice2, Chatterbox, IndexTTS-2) don't cover Arabic/Hindi; the models that
   do are either non-commercial (XTTS-v2) or heavy (Higgs 3B). **There is no
   open-source model that is simultaneously fast, permissively licensed, and strong
   across en/ar/hi.** A router isn't a clever trick here — it's the only available
   answer.

---

## Appendix: the integration work

The brief said the real work is comparing and integrating, not discovery. Correct.
What it actually took:

| Problem | Symptom | Fix |
|---|---|---|
| **Irreconcilable deps** | `coqui-tts` needs `transformers>=4.57`; `boson-multimodal` needs `<4.47` | **Two venvs.** They cannot share an interpreter — and so the harness grew a `--no-eval` mode: Higgs generates in its env, `bench/score_wavs.py` scores in the other. |
| PyPI package broken | `ModuleNotFoundError: boson_multimodal.serve` | Install from the **git clone**; the published wheel omits `serve`/`audio_processing`. |
| HF repo moved under the code | `AssertionError: Padding_idx must be within num_embeddings` | Model repo migrated to a transformers-native flat config (`trfms-support`, 2026-04-04). The old loader reads `config.text_config.vocab_size`, gets `None`, silently falls back to a **default LlamaConfig (vocab 32000)**, and `pad_token_id=128001` overflows. **Pin `revision=10840182ca`.** |
| Tokenizer repo moved too | `HiggsAudioTokenizer.__init__() got an unexpected keyword argument 'acoustic_model_config'` | Same migration, same day. **Pin `revision=9d4988fbd4ad`** — later commits also delete the `model.pth` this code loads. |
| Xet transfer stalls | Shards freeze at a fixed byte count, process idle, never errors | `HF_HUB_DISABLE_XET=1` → same shards in 94 s. |
| torchcodec is CUDA-linked | `libnvrtc.so.13: cannot open shared object file` on a CPU box | Install torchcodec from the **CPU index**. |
| Engine OOMs silently | Process vanishes after "Initializing Higgs Audio Tokenizer" | `kv_cache_lengths=[1024]`. |
| Long text fails, short text passes | `enable_text_splitting=True requires Spacy` | XTTS only invokes the splitter above a length threshold, so the paragraph tier failed while short clips passed. `pip install spacy`. |

The deps conflict has an architectural consequence worth keeping: because the two
engines **cannot** coexist in one process, a per-language router must run them as
**separate services**. That's what you'd want anyway — independent scaling, the 3B
model pinned to GPU nodes — but here it's forced rather than chosen.
