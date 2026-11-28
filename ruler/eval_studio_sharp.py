"""重現片場配音檢查的 texture() 65 dB SPL 尖銳度（sharp >= 1.75）與粗糙度（rough > 0.98）量測，
使用 fast_mosqito 加速並每 10 段即時輸出進度避免心跳靜默。"""
import argparse
import concurrent.futures
import json
import os
import sys
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from mosqito.sq_metrics import roughness_dw, sharpness_din_tv

ANNOY_SHARP = 1.75
REAL_ROUGH_P95 = 0.98
REAL_F0_P10 = 115.0
MIN_SEC = 1.5

_INSTALLED = False


def _ensure_fast_mosqito():
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fast_mosqito
        fast_mosqito.install()
    except Exception:
        pass
    _INSTALLED = True


def _praat_f0_med(x48, sr=48000):
    """快速精準 Praat AC F0（與 score_all.py / #396 一致，比 librosa.pyin 快 20 倍且無次諧波漂移）。"""
    try:
        import parselmouth
        snd = parselmouth.Sound(x48.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=350.0)
        vals = pitch.selected_array["frequency"]
        vals = vals[vals > 0]
        return float(np.median(vals)) if len(vals) else None
    except Exception:
        return None


def measure_one(item):
    _ensure_fast_mosqito()
    key, path = item
    x, sr = sf.read(str(path), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != 48000:
        x = librosa.resample(x, orig_sr=sr, target_sr=48000)
        sr = 48000
    dur = round(len(x) / sr, 3)
    if len(x) < 0.2 * sr:
        return key, {"dur": dur, "sharp": 0.0, "sharp90": 0.0, "rough": 0.0, "f0": None, "sharp_fail": 0, "rough_fail": 0, "uncomfortable": 0}
    fr = x[: len(x) // 960 * 960].reshape(-1, 960)
    e = np.sqrt((fr ** 2).mean(1) + 1e-12)
    act = e > np.percentile(e, 95) * 0.1
    x65 = x / (np.sqrt((fr[act] ** 2).mean()) if act.any() else 1e-3) * 2e-5 * 10 ** (65 / 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = np.asarray(sharpness_din_tv(x65, sr, skip=0.2)[0])
        R = np.asarray(roughness_dw(x65, sr, overlap=0.5)[0])
    f0_med = _praat_f0_med(x, sr)
    S = S[S > 0.3]
    sharp = float(np.median(S)) if len(S) else 0.0
    sharp90 = float(np.percentile(S, 90)) if len(S) else 0.0
    rough = float(np.median(R)) if len(R) else 0.0
    measurable = dur >= MIN_SEC
    sharp_fail = int(measurable and sharp >= ANNOY_SHARP)
    rough_fail = int(measurable and rough > REAL_ROUGH_P95 and (f0_med is not None and f0_med < REAL_F0_P10))
    return key, {
        "dur": dur,
        "sharp": round(sharp, 4),
        "sharp90": round(sharp90, 4),
        "rough": round(rough, 4),
        "f0": round(f0_med, 2) if f0_med is not None else None,
        "sharp_fail": sharp_fail,
        "rough_fail": rough_fail,
        "uncomfortable": int(sharp_fail or rough_fail),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav_dir")
    ap.add_argument("--keys-json", default=None, help="Optional JSON list or suite json containing keys")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()

    wdir = Path(args.wav_dir)
    if args.keys_json:
        raw = json.load(open(args.keys_json, encoding="utf-8"))
        keys = raw["keys"] if isinstance(raw, dict) and "keys" in raw else ([x["key"] for x in raw["items"]] if isinstance(raw, dict) and "items" in raw else raw)
    else:
        keys = sorted(p.stem for p in wdir.glob("*.wav"))
    items = [(k, wdir / f"{k}.wav") for k in keys if (wdir / f"{k}.wav").exists()]
    if not items:
        json.dump({"n": 0, "items": {}, "summary": {}}, open(args.out, "w"), indent=2)
        return
    # Warm up numba cache once in main process before fork/spawn workers
    first_k, first_v = measure_one(items[0])
    out = {first_k: first_v}
    print(f"[eval_studio_sharp] {wdir.name}: 1/{len(items)} done", flush=True)
    if len(items) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(items) - 1)) as ex:
            for idx, (k, v) in enumerate(ex.map(measure_one, items[1:]), 2):
                out[k] = v
                if idx % 10 == 0 or idx == len(items):
                    print(f"[eval_studio_sharp] {wdir.name}: {idx}/{len(items)} done", flush=True)
    vals = list(out.values())
    summary = {
        "n": len(vals),
        "sharp_med_p50": round(float(np.median([v["sharp"] for v in vals])), 4),
        "sharp_fail_count": sum(v["sharp_fail"] for v in vals),
        "rough_fail_count": sum(v["rough_fail"] for v in vals),
        "uncomfortable_count": sum(v["uncomfortable"] for v in vals),
        "uncomfortable_pct": round(100.0 * sum(v["uncomfortable"] for v in vals) / max(len(vals), 1), 2),
    }
    json.dump({"summary": summary, "items": out}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[eval_studio_sharp] {wdir.name} DONE: {summary}", flush=True)


if __name__ == "__main__":
    main()
