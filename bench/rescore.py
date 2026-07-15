r"""Recompute WER for existing runs from stored ASR transcripts.

Why this exists: the first version of `metrics.normalize` stripped punctuation
with `re.sub(r"[^\w\s]", " ", t)`, which deletes Devanagari matras and Arabic
harakat (they are combining marks, not alnum). Every Hindi/Arabic WER produced
before that fix is wrong.

Because run_bench stores the verbatim `asr_hyp` for every clip, the fix does NOT
require regenerating any audio — we can re-score from the transcripts. That is
the entire reason the harness records hypotheses instead of just numbers.

Usage: python -m bench.rescore          # rewrites wer in outputs/results*.json
"""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import wer
from .texts import REFERENCE_TRANSCRIPT, TEXTS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main():
    files = sorted(OUT.glob("results*.json"))
    if not files:
        raise SystemExit("no outputs/results*.json")

    for f in files:
        d = json.loads(f.read_text())
        changed = 0

        # Re-score the ASR noise floor (measured on the human reference clip).
        if "reference_asr_hyp" in d and "asr_noise_floor" in d:
            old = d["asr_noise_floor"].get("hi")
            new = wer(REFERENCE_TRANSCRIPT, d["reference_asr_hyp"], "hi")
            if old is None or abs(old - new) > 1e-9:
                d["asr_noise_floor"]["hi"] = round(new, 4)
                print(f"{f.name}: noise floor {old} -> {round(new,4)}")

        for r in d["records"]:
            if r.get("status") != "ok" or not r.get("asr_hyp"):
                continue
            src = TEXTS[r["lang"]][r["tier"]]
            new = round(wer(src, r["asr_hyp"], r["lang"]), 4)
            if abs(r.get("wer", -1) - new) > 1e-9:
                r["wer_before_fix"] = r.get("wer")
                r["wer"] = new
                changed += 1

        d["rescored"] = True
        d["rescore_note"] = (
            "WER recomputed from stored asr_hyp after fixing normalize(): the "
            "old [^\\w\\s] punctuation strip was deleting Devanagari matras and "
            "Arabic harakat. Audio was NOT regenerated; transcripts are verbatim "
            "from the original run."
        )
        f.write_text(json.dumps(d, ensure_ascii=False, indent=2))
        print(f"{f.name}: rescored {changed} records")


if __name__ == "__main__":
    main()
