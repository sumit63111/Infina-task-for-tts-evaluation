# Benchmark results

> **All timings on CPU.** No GPU was available on the benchmark host; see *Hardware* below. Latency/RTF figures are therefore a CPU floor, not the numbers this stack would post on a GPU. This is called out explicitly because §3 of the brief targets assume typical GPU serving.

## Hardware / environment

- **CPU:** AMD EPYC 9354P 32-Core Processor (8 cores)
- **GPU:** none (CPU-only run)
- **torch:** 2.13.0+cpu | **python:** 3.12.3
- **ASR (round-trip WER judge):** faster-whisper large-v3 (int8)
- **Speaker similarity:** resemblyzer GE2E d-vector
- **Reference clip:** `refs/cloning_24k.wav`

## ASR noise floor (the control)

Round-trip WER conflates TTS errors with ASR errors. To separate them we ran the **real human reference clip** through the same ASR:

- **Hindi (human reference):** 24.0% WER

> This is the floor. Any synthetic clip in that language is being judged by an ASR that already mis-scores the *human original* by this much, so WER at or near the floor means the TTS is not the bottleneck. Most of this floor is **script choice, not misrecognition**: Whisper writes code-mixed English terms in Devanagari (`अकाउंट`) where the source text uses Latin (`account`). The words are correct; the spelling convention is not. See WRITEUP.md.

## Per-pipeline results

Targets: TTFA ≤0.5s · full-clip ≤2s · RTF ≤0.5 · WER ≤10% · cosine ≥0.75

### `higgs`

| Lang | Tier | n | TTFA (s) | Full clip (s) | Audio (s) | RTF | WER | Cosine | Targets met |
|---|---|---|---|---|---|---|---|---|---|
| Arabic (MSA) | short | 1 | — — | 230.08 ❌ | 6.56 | 35.07 ❌ | 63.6% ❌ | 0.917 ✅ | **1/4** |
| English | short | 1 | — — | 121.02 ❌ | 3.32 | 36.45 ❌ | 0.0% ✅ | 0.886 ✅ | **2/4** |
| Hindi | short | 1 | — — | 176.93 ❌ | 4.40 | 40.21 ❌ | 27.3% ❌ | 0.913 ✅ | **1/4** |

### `xtts_v2`

| Lang | Tier | n | TTFA (s) | Full clip (s) | Audio (s) | RTF | WER | Cosine | Targets met |
|---|---|---|---|---|---|---|---|---|---|
| Arabic (MSA) | hard | 1 | 2.81 ❌ | 189.85 ❌ | 23.22 | 8.18 ❌ | 86.4% ❌ | 0.880 ✅ | **1/4** |
| Arabic (MSA) | long | 1 | 3.14 ❌ | 82.85 ❌ | 18.25 | 4.54 ❌ | 9.1% ✅ | 0.928 ✅ | **2/4** |
| Arabic (MSA) | short | 3 | 2.55 ±0.11 ❌ | 20.40 ±2.21 ❌ | 6.10 ±0.34 | 3.33 ±0.19 ❌ | 0.0% ✅ | 0.893 ±0.003 ✅ | **2/4** |
| English | hard | 1 | 3.04 ❌ | 190.16 ❌ | 22.20 | 8.57 ❌ | 53.8% ❌ | 0.866 ✅ | **1/4** |
| English | long | 1 | 3.89 ❌ | 100.47 ❌ | 17.88 | 5.62 ❌ | 4.3% ✅ | 0.898 ✅ | **2/4** |
| English | short | 3 | 2.59 ±0.13 ❌ | 16.05 ±5.00 ❌ | 4.26 ±0.61 | 3.70 ±0.75 ❌ | 0.0% ✅ | 0.843 ±0.011 ✅ | **2/4** |
| Hindi | hard | 1 | 4.64 ❌ | 127.31 ❌ | 19.04 | 6.69 ❌ | 58.0% ❌ | 0.905 ✅ | **1/4** |
| Hindi | long | 1 | 2.75 ❌ | 100.56 ❌ | 18.10 | 5.56 ❌ | 61.9% ❌ | 0.921 ✅ | **1/4** |
| Hindi | short | 3 | 2.65 ±0.02 ❌ | 19.57 ±3.07 ❌ | 5.20 ±0.17 | 3.76 ±0.55 ❌ | 57.6% ±18.7 ❌ | 0.882 ±0.002 ✅ | **1/4** |

## What the ASR actually heard

Verbatim round-trip transcripts (this is the evidence behind the WER column):

| Pipeline | Lang | Tier | ASR transcript |
|---|---|---|---|
| higgs | en | short | Please open your account and select a scheme before you continue. |
| higgs | ar | short | من فضلك افتح حسابك وافتح انصات استثمار قبل ان تكمل الميليا.  بيني دي اسكت |
| higgs | hi | short | क्रिपिया अपना खाता खोलिये और आगे बढ़ने से पहले योजना चुनिये. |
| xtts_v2 | en | hard | Your Portfolio ₹27,635,237 was credited with ₹45,250 on 13 July, 2026.  An Anjali from 24 Hours Woken 24 Hours |
| xtts_v2 | ar | hard | تم إيداع مبلغ 25 نوبيا في حسانك رقم 27 مليون و 635 و 35  تاريخ 13 يوليو 2017 و 30 بي تاريخ 13 يوليو 2019  صافي |
| xtts_v2 | hi | hard | अपना आकांट ओपन करने के लिए पहले प्राजाक पर जाइए  फिर मुख्या और फुन्स फिर उच्छा सेया बुरी या शिक्पा चाकर के लिए |
| xtts_v2 | en | long | To open your investment account, first go to the Transacts section, then choose Mutual  Funds.  From there, yo |
| xtts_v2 | ar | long | لفتح حساب الاستثمار الخاص بك، انتقل أولا إلى قسم المعاملات، ثم اختر الصناديق المشتركة.  بعد ذلك، يمكنك اختيار  |
| xtts_v2 | hi | long | अपना निरेश खाता खोलने के लिए सबसे पहले लेंग लिन वाले भाग में जाएए  फिर म्यूचुल फर्मिच रहें  वहाँ जिन्यों म्यूच |
| xtts_v2 | en | short | Please open your account and select a scheme before you continue. |
| xtts_v2 | en | short | Please open your account and select a scheme before you continue. |
| xtts_v2 | en | short | Please open your account and select a scheme before you continue. |
| xtts_v2 | ar | short | من فضلك افتح حسابك واختر صندوق الاستثمار قبل أن تكمل العملية. |
| xtts_v2 | ar | short | من فضلك افتح حسابك واختر صندوق الاستثمار قبل أن تكمل العملية |
| xtts_v2 | ar | short | من فضلك افتح حسابك واختر صندوق الاستثمار قبل أن تكمل العملية. |
| xtts_v2 | hi | short | क्रेपिया अपना खाता खोलिये और आगे बढ़ने से पहले यूजना चुनिये |
| xtts_v2 | hi | short | कृपया आपना खाता खोलिये और या अनुभाने शिर्षे में अभी महिते हैं। |
| xtts_v2 | hi | short | प्रुंपिया अवन्या कहाता खोली और आगे बढ़ने से पहले योजिना चुने। |
