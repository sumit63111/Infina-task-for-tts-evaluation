"""Render outputs/results.json -> docs/RESULTS.md.

Aggregates repeated trials into mean +- std and scores every cell against the
targets in section 3 of the brief. Deliberately does NOT hide misses: a red X
next to a number we did not hit is the point of the exercise.

Usage: python -m bench.make_table
"""

from __future__ import annotations

import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_MD = ROOT / "docs" / "RESULTS.md"


def load_all() -> dict:
    """Merge every outputs/results*.json.

    Runs are split across files (short-tier gets more trials than long/hard, and
    Higgs runs in a different venv entirely), so the table is assembled from all
    of them. Hardware/ASR metadata is taken from the first file; they are all
    produced on the same host.
    """
    files = sorted((ROOT / "outputs").glob("results*.json"))
    if not files:
        raise SystemExit("no outputs/results*.json — run bench.run_bench first")
    merged = None
    for f in files:
        d = json.loads(f.read_text())
        if merged is None:
            merged = d
            merged["_source_files"] = [f.name]
        else:
            merged["records"].extend(d["records"])
            merged["_source_files"].append(f.name)
            merged.setdefault("asr_noise_floor", {}).update(d.get("asr_noise_floor", {}))
    return merged

# Section 3 targets from the brief.
TARGETS = {
    "ttfa_s": ("<= 0.5 s (streaming)", lambda v: v is not None and v <= 0.5),
    "total_s": ("<= 2 s (batch full clip)", lambda v: v is not None and v <= 2.0),
    "rtf": ("<= 0.5", lambda v: v is not None and v <= 0.5),
    "wer": ("<= 10%", lambda v: v is not None and v <= 0.10),
    "cosine": (">= 0.75", lambda v: v is not None and v >= 0.75),
}

LANG_NAME = {"en": "English", "ar": "Arabic (MSA)", "hi": "Hindi"}


def agg(vals: list[float]) -> tuple[float, float] | tuple[None, None]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return stats.mean(vals), stats.pstdev(vals)


def fmt(mean, sd, unit="", pct=False, nd=2):
    if mean is None:
        return "—"
    m = mean * 100 if pct else mean
    s = sd * 100 if pct else sd
    base = f"{m:.{nd}f}{unit}"
    return base if not s else f"{base} ±{s:.{nd}f}"


def mark(ok: bool | None) -> str:
    return {True: "✅", False: "❌", None: "—"}[ok]


def main():
    d = load_all()
    hw = d["hardware"]
    recs = [r for r in d["records"] if r.get("status") == "ok"]

    groups = defaultdict(list)
    for r in recs:
        groups[(r["pipeline"], r["lang"], r["tier"])].append(r)

    L = []
    L.append("# Benchmark results\n")
    L.append("> **All timings on CPU.** No GPU was available on the benchmark host; "
             "see *Hardware* below. Latency/RTF figures are therefore a CPU floor, "
             "not the numbers this stack would post on a GPU. This is called out "
             "explicitly because §3 of the brief targets assume typical GPU serving.\n")

    L.append("## Hardware / environment\n")
    L.append(f"- **CPU:** {hw['cpu']} ({hw['cores']} cores)")
    L.append(f"- **GPU:** {hw['gpu']}")
    L.append(f"- **torch:** {hw['torch']} | **python:** {hw['python']}")
    L.append(f"- **ASR (round-trip WER judge):** {d['asr']['model']} ({d['asr']['compute']})")
    L.append(f"- **Speaker similarity:** {d['speaker_encoder']}")
    L.append(f"- **Reference clip:** `{d['reference_clip']}`\n")

    floor = d.get("asr_noise_floor", {})
    if floor:
        L.append("## ASR noise floor (the control)\n")
        L.append("Round-trip WER conflates TTS errors with ASR errors. To separate them we "
                 "ran the **real human reference clip** through the same ASR:\n")
        for lang, v in floor.items():
            L.append(f"- **{LANG_NAME.get(lang, lang)} (human reference):** {v*100:.1f}% WER")
        L.append("")
        L.append("> This is the floor. Any synthetic clip in that language is being judged by "
                 "an ASR that already mis-scores the *human original* by this much, so WER at "
                 "or near the floor means the TTS is not the bottleneck. Most of this floor is "
                 "**script choice, not misrecognition**: Whisper writes code-mixed English terms "
                 "in Devanagari (`अकाउंट`) where the source text uses Latin (`account`). "
                 "The words are correct; the spelling convention is not. See WRITEUP.md.\n")

    L.append("## Per-pipeline results\n")
    L.append("Targets: TTFA ≤0.5s · full-clip ≤2s · RTF ≤0.5 · WER ≤10% · cosine ≥0.75\n")

    pipes = sorted({k[0] for k in groups})
    for p in pipes:
        L.append(f"### `{p}`\n")
        L.append("| Lang | Tier | n | TTFA (s) | Full clip (s) | Audio (s) | RTF | WER | Cosine | Targets met |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for (pp, lang, tier), rs in sorted(groups.items()):
            if pp != p:
                continue
            n = len(rs)
            ttfa_m, ttfa_s = agg([r.get("ttfa_s") for r in rs])
            tot_m, tot_s = agg([r.get("total_s") for r in rs])
            aud_m, aud_s = agg([r.get("audio_s") for r in rs])
            rtf_m, rtf_s = agg([r.get("rtf") for r in rs])
            wer_m, wer_s = agg([r.get("wer") for r in rs])
            cos_m, cos_s = agg([r.get("cosine") for r in rs])

            checks = []
            if ttfa_m is not None:
                checks.append(TARGETS["ttfa_s"][1](ttfa_m))
            else:
                checks.append(TARGETS["total_s"][1](tot_m))
            checks += [TARGETS["rtf"][1](rtf_m), TARGETS["wer"][1](wer_m), TARGETS["cosine"][1](cos_m)]
            met = f"{sum(1 for c in checks if c)}/{len(checks)}"

            L.append(
                f"| {LANG_NAME.get(lang, lang)} | {tier} | {n} | "
                f"{fmt(ttfa_m, ttfa_s)} {mark(TARGETS['ttfa_s'][1](ttfa_m) if ttfa_m is not None else None)} | "
                f"{fmt(tot_m, tot_s)} {mark(TARGETS['total_s'][1](tot_m))} | "
                f"{fmt(aud_m, aud_s)} | "
                f"{fmt(rtf_m, rtf_s)} {mark(TARGETS['rtf'][1](rtf_m))} | "
                f"{fmt(wer_m, wer_s, unit='%', pct=True, nd=1)} {mark(TARGETS['wer'][1](wer_m))} | "
                f"{fmt(cos_m, cos_s, nd=3)} {mark(TARGETS['cosine'][1](cos_m))} | "
                f"**{met}** |"
            )
        L.append("")

    # Failures / unsupported are part of the result, not an omission.
    bad = [r for r in d["records"] if r.get("status") != "ok"]
    if bad:
        L.append("## Runs that did not produce audio\n")
        L.append("| Pipeline | Lang | Tier | Status | Detail |")
        L.append("|---|---|---|---|---|")
        for r in bad:
            L.append(f"| {r.get('pipeline','—')} | {r.get('lang','—')} | {r.get('tier','—')} | "
                     f"{r.get('status')} | `{str(r.get('error',''))[:90]}` |")
        L.append("")

    L.append("## What the ASR actually heard\n")
    L.append("Verbatim round-trip transcripts (this is the evidence behind the WER column):\n")
    L.append("| Pipeline | Lang | Tier | ASR transcript |")
    L.append("|---|---|---|---|")
    for r in recs:
        t = (r.get("asr_hyp") or "").replace("|", "\\|")[:110]
        L.append(f"| {r['pipeline']} | {r['lang']} | {r['tier']} | {t} |")
    L.append("")

    OUT_MD.parent.mkdir(exist_ok=True)
    OUT_MD.write_text("\n".join(L))
    print(f"[✓] wrote {OUT_MD} ({len(recs)} ok / {len(bad)} failed)")


if __name__ == "__main__":
    main()
