"""Generate a blind MOS + speaker-similarity listening sheet.

MOS is the one metric in §3 that cannot be automated — it needs human ears.
This builds a randomized, blind rating sheet so the scores mean something:

  * Clips are shuffled and given opaque IDs, so a rater cannot see which model
    made which clip (otherwise you just measure the rater's prior).
  * The REAL human reference clip is injected as a hidden anchor. If a rater
    doesn't score the human clip highest, their column is noise and should be
    dropped. This is the sanity check that makes a small panel defensible.
  * Two scales, per the brief: naturalness (1-5) and same-speaker (1-5).

Usage:
    python -m bench.mos_sheet            # writes docs/mos_sheet.csv + key
Then: send the shuffled clips + CSV to raters, collect, and run:
    python -m bench.mos_score docs/mos_sheet_filled.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# Fixed seed: the shuffle must be reproducible or the key is worthless.
SEED = 20260715


def opaque_id(s: str) -> str:
    return "clip_" + hashlib.sha1(s.encode()).hexdigest()[:8]


def main():
    from .make_table import load_all  # merges every outputs/results*.json

    d = load_all()
    recs = [r for r in d["records"] if r.get("status") == "ok"]

    items = [
        {"true_source": r["pipeline"], "lang": r["lang"], "tier": r["tier"], "wav": r["wav"]}
        for r in recs
    ]
    # Hidden human anchor.
    items.append({
        "true_source": "HUMAN_REFERENCE_ANCHOR",
        "lang": "hi",
        "tier": "reference",
        "wav": d["reference_clip"],
    })

    for it in items:
        it["clip_id"] = opaque_id(it["wav"])

    rng = random.Random(SEED)
    shuffled = items[:]
    rng.shuffle(shuffled)

    DOCS.mkdir(exist_ok=True)

    # Blind sheet — no model names.
    sheet = DOCS / "mos_sheet.csv"
    with sheet.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "language", "naturalness_1_5", "same_speaker_1_5", "notes"])
        for it in shuffled:
            w.writerow([it["clip_id"], it["lang"], "", "", ""])

    # Key — kept separate so it isn't handed to raters.
    key = DOCS / "mos_key.csv"
    with key.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "true_source", "lang", "tier", "wav"])
        for it in shuffled:
            w.writerow([it["clip_id"], it["true_source"], it["lang"], it["tier"], it["wav"]])

    print(f"[✓] {sheet}  ({len(shuffled)} clips, blind)")
    print(f"[✓] {key}    (KEY — do not send to raters)")
    print("\nScales:")
    print("  naturalness: 1=robotic, 3=acceptable, 5=indistinguishable from human")
    print("  same_speaker: 1=clearly different person, 5=clearly the same person")
    print("\nValidity check: any rater who does not give the hidden human anchor")
    print("the top naturalness score in its language should be discarded.")


if __name__ == "__main__":
    main()
