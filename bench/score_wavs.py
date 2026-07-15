"""Score already-generated wavs (WER + speaker cosine) from the eval env.

Companion to `run_bench --no-eval`. The Higgs env is pinned to transformers<4.47
and cannot host faster-whisper/resemblyzer without endangering that pin, so Higgs
generates audio there and we score it here, in the eval env.

Usage:
    python -m bench.score_wavs outputs/results_higgs_short.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import ASR, SpeakerEncoder, wer
from .texts import REFERENCE_TRANSCRIPT, TEXTS

ROOT = Path(__file__).resolve().parent.parent
REF_24K = ROOT / "refs" / "shivangee_ref_24k.wav"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="outputs/results*.json to fill in")
    a = ap.parse_args()

    print("[*] loading ASR + speaker encoder ...")
    asr = ASR("large-v3", "cpu")
    spk = SpeakerEncoder()

    for path in a.results:
        p = Path(path)
        d = json.loads(p.read_text())

        # Fill the noise floor if the generating env couldn't.
        if not d.get("asr_noise_floor"):
            ref_hyp = asr.transcribe(str(REF_24K), "hi")
            d["reference_asr_hyp"] = ref_hyp
            d["asr_noise_floor"] = {"hi": round(wer(REFERENCE_TRANSCRIPT, ref_hyp, "hi"), 4)}
            print(f"    noise floor (hi): {d['asr_noise_floor']['hi']*100:.1f}%")

        n = 0
        for r in d["records"]:
            if r.get("status") != "ok" or r.get("wer") is not None:
                continue
            w_path = ROOT / r["wav"]
            if not w_path.exists():
                print(f"[!] missing {w_path}")
                continue
            src = TEXTS[r["lang"]][r["tier"]]
            hyp = asr.transcribe(str(w_path), r["lang"])
            r["asr_hyp"] = hyp
            r["wer"] = round(wer(src, hyp, r["lang"]), 4)
            r["cosine"] = round(spk.similarity(str(REF_24K), str(w_path)), 4)
            n += 1
            print(f"    {r['pipeline']} {r['lang']}_{r['tier']}: "
                  f"wer={r['wer']*100:.1f}% cos={r['cosine']:.3f}")

        d["scored_externally"] = True
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2))
        print(f"[✓] {p.name}: scored {n} records")


if __name__ == "__main__":
    main()
