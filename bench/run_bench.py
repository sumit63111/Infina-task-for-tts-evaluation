"""Benchmark harness: runs every (pipeline x language x tier) and measures S3 metrics.

Usage:
    python -m bench.run_bench --pipelines xtts_v2 --langs en ar hi
    python -m bench.run_bench --pipelines xtts_v2 higgs --langs hi --tiers short

Outputs:
    outputs/<pipeline>/<lang>_<tier>.wav   generated audio
    outputs/results.json                   raw per-run records
    docs/RESULTS.md                        rendered comparison table

Design notes that matter for the numbers being honest:
  * Every pipeline gets ONE warm-up generation before timing starts. Otherwise
    the first run absorbs lazy CUDA/graph/kernel init and TTFA is meaningless.
  * Speaker-conditioning latents are computed outside the timer (see xtts_v2.py)
    and reported separately as cond_s.
  * The reference human clip is transcribed too, giving an ASR noise floor per
    language. Round-trip WER above that floor is the part attributable to TTS.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .metrics import ASR, SpeakerEncoder, signal_stats, wer
from .texts import LANGS, REFERENCE_TRANSCRIPT, TEXTS, TIERS, word_count

ROOT = Path(__file__).resolve().parent.parent
REF_24K = ROOT / "refs" / "shivangee_ref_24k.wav"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"


def build_pipeline(name: str, device: str):
    if name == "xtts_v2":
        from pipelines.xtts_v2 import XTTSv2Pipeline

        return XTTSv2Pipeline(device=device)
    if name == "higgs":
        from pipelines.higgs_audio import HiggsAudioPipeline

        # max_new_tokens must stay under the single 1024-entry KV cache we can
        # afford on this box (see HiggsAudioPipeline.kv_cache_lengths); the 2048
        # default would overrun it.
        return HiggsAudioPipeline(device=device, max_new_tokens=768,
                                  kv_cache_lengths=[1024])
    raise ValueError(f"unknown pipeline: {name}")


def hardware_info() -> dict:
    cpu = "unknown"
    try:
        out = subprocess.run(
            ["grep", "-m1", "model name", "/proc/cpuinfo"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        cpu = out.split(":", 1)[1].strip() if ":" in out else cpu
    except Exception:
        pass
    import torch

    return {
        "cpu": cpu,
        "cores": __import__("os").cpu_count(),
        "gpu": "none (CPU-only run)" if not torch.cuda.is_available() else torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def run(pipelines: list[str], langs: list[str], tiers: list[str], device: str,
        trials: int = 1, out_name: str = "results.json", no_eval: bool = False) -> dict:
    OUT.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)

    # `no_eval` exists because of the hard dependency split: the Higgs env is
    # pinned to transformers<4.47 and cannot host the eval stack without risking
    # the pin. So Higgs runs generate-only here, and `bench.score_wavs` scores the
    # resulting wavs afterwards from the XTTS/eval env. Generation and scoring are
    # separate concerns anyway; the two-venv constraint just forced us to admit it.
    asr = spk = None
    ref_hyp, noise_floor = None, {}
    if not no_eval:
        print("[*] loading ASR (whisper large-v3, int8) ...")
        asr = ASR("large-v3", device)
        print("[*] loading speaker encoder ...")
        spk = SpeakerEncoder()

        # --- ASR noise floor on the real human reference clip ---------------
        # This is the control. Without it we cannot separate "TTS mispronounced
        # it" from "Whisper can't do code-mixed Hindi".
        print("[*] measuring ASR noise floor on the human reference clip ...")
        ref_hyp = asr.transcribe(str(REF_24K), "hi")
        floor = wer(REFERENCE_TRANSCRIPT, ref_hyp, "hi")
        print(f"    reference (human, hi) round-trip WER = {floor*100:.1f}%")
        noise_floor = {"hi": floor}

    records = []
    for pname in pipelines:
        print(f"\n=== pipeline: {pname} ===")
        try:
            pipe = build_pipeline(pname, device)
            pipe.load()
            print(f"[*] {pname} loaded in {pipe.load_s:.1f}s")
        except Exception as e:
            print(f"[!] {pname} FAILED TO LOAD: {type(e).__name__}: {e}")
            records.append({"pipeline": pname, "status": "load_failed", "error": str(e)[:300]})
            continue

        pdir = OUT / pname
        pdir.mkdir(exist_ok=True)

        # --- warm-up (untimed, discarded) ---
        try:
            print("[*] warm-up ...")
            pipe.synth("This is a warm up sentence.", "en", str(REF_24K))
        except Exception as e:
            print(f"[!] warm-up failed: {type(e).__name__}: {e}")

        for lang in langs:
            if not pipe.supports(lang):
                print(f"[-] {pname} does not support {lang}, skipping")
                records.append({"pipeline": pname, "lang": lang, "status": "unsupported"})
                continue
            for tier in tiers:
                text = TEXTS[lang][tier]
                # XTTS/Higgs both sample stochastically, so a single run is not a
                # measurement — it's an anecdote. Repeat and report mean +- std.
                for trial in range(trials):
                    tag = f"{lang}_{tier}" + (f"_t{trial+1}" if trials > 1 else "")
                    wav_path = pdir / f"{tag}.wav"
                    print(f"[>] {pname} {tag} ({word_count(text)} words) ...", flush=True)
                    try:
                        r = pipe.synth(text, lang, str(REF_24K))
                        if len(r.audio) == 0:
                            raise RuntimeError("empty audio")
                        sf.write(str(wav_path), r.audio, r.sr)

                        if no_eval:
                            hyp, w, cos = None, None, None
                        else:
                            hyp = asr.transcribe(str(wav_path), lang)
                            w = wer(text, hyp, lang)
                            cos = spk.similarity(str(REF_24K), str(wav_path))
                        stats = signal_stats(r.audio, r.sr)

                        rec = {
                            "pipeline": pname,
                            "lang": lang,
                            "tier": tier,
                            "trial": trial + 1,
                            "status": "ok",
                            "words": word_count(text),
                            "wav": str(wav_path.relative_to(ROOT)),
                            "ttfa_s": round(r.ttfa_s, 3) if r.ttfa_s is not None else None,
                            "total_s": round(r.total_s, 3),
                            "audio_s": round(r.duration_s, 3),
                            "rtf": round(r.rtf, 3),
                            "wer": round(w, 4) if w is not None else None,
                            "cosine": round(cos, 4) if cos is not None else None,
                            "asr_hyp": hyp,
                            "signal": stats,
                            "meta": r.meta,
                        }
                        records.append(rec)
                        if no_eval:
                            print(f"    ttfa={rec['ttfa_s']}s rtf={rec['rtf']} "
                                  f"dur={rec['audio_s']}s (eval deferred to bench.score_wavs)")
                        else:
                            print(f"    ttfa={rec['ttfa_s']}s rtf={rec['rtf']} "
                                  f"wer={w*100:.1f}% cos={cos:.3f} dur={rec['audio_s']}s")
                    except Exception as e:
                        print(f"[!] FAILED: {type(e).__name__}: {str(e)[:160]}")
                        records.append({
                            "pipeline": pname, "lang": lang, "tier": tier,
                            "trial": trial + 1,
                            "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                        })

    result = {
        "hardware": hardware_info(),
        "device": device,
        "asr": {"model": "faster-whisper large-v3", "compute": "int8"},
        "speaker_encoder": "resemblyzer GE2E d-vector",
        "reference_clip": str(REF_24K.relative_to(ROOT)),
        "asr_noise_floor": noise_floor,
        "reference_asr_hyp": ref_hyp,
        "records": records,
    }
    (OUT / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n[✓] wrote {OUT/out_name}  ({len(records)} records)")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", nargs="+", default=["xtts_v2"])
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--tiers", nargs="+", default=TIERS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trials", type=int, default=1,
                    help="repeats per condition; >1 gives mean+-std (sampling is stochastic)")
    ap.add_argument("--no-eval", action="store_true",
                    help="generate audio only; score later with bench.score_wavs "
                         "(needed for the Higgs env, which cannot host the eval stack)")
    ap.add_argument("--out", default="results.json",
                    help="filename under outputs/; make_table merges all results*.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    run(a.pipelines, a.langs, a.tiers, a.device, a.trials, a.out, a.no_eval)
    print(f"[✓] total wall-clock: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
