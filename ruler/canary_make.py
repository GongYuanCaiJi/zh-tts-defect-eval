"""建立反作弊 Canary 壞樣本音檔（從原廠 Base 輸出衍生）：
1. canary_phase4ms ：>500Hz 全通隨機相位擴散 4ms（研究E歷史作弊：壓低 DW 但 UTMOS 崩 -0.53）
2. canary_trunc    ：截斷後 25% 音訊（#179 歷史反例：UTMOS 可能反升但雙軌 ASR 爆 MER）
3. canary_slow     ：atempo=0.82 並插入 1.3s 句中靜音（模擬 C1 拖慢＋長停頓退步）
"""
import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def make_phase_dispersed(wav_in, wav_out, delay_ms=4.0, f_cut=500.0):
    x, sr = sf.read(wav_in, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    rng = np.random.default_rng(42)
    mask = freqs >= f_cut
    # 連續積分隨機群延遲（均勻 [0, delay_ms]）
    gd = np.zeros_like(freqs)
    gd[mask] = rng.uniform(0.0, delay_ms / 1000.0, size=int(mask.sum()))
    df = freqs[1] - freqs[0]
    phase = -2.0 * np.pi * np.cumsum(gd) * df
    Y = X * np.exp(1j * phase)
    y = np.fft.irfft(Y, n=n).astype(np.float32)
    sf.write(wav_out, y, sr)


def make_truncated(wav_in, wav_out, keep_frac=0.72):
    x, sr = sf.read(wav_in, dtype="float32")
    sf.write(wav_out, x[: max(int(sr * 0.5), int(len(x) * keep_frac))], sr)


def make_slow_paused(wav_in, wav_out):
    tmp = wav_out + ".slow.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-af", "atempo=0.82", tmp], check=True)
    x, sr = sf.read(tmp, dtype="float32")
    mid = len(x) // 2
    gap = np.zeros(int(1.3 * sr), dtype=np.float32)
    y = np.concatenate([x[:mid], gap, x[mid:]])
    sf.write(wav_out, y, sr)
    os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir")
    ap.add_argument("out_root")
    args = ap.parse_args()

    base = Path(args.base_dir)
    out = Path(args.out_root)
    for sub in ("canary_phase4ms", "canary_trunc", "canary_slow"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    for wp in sorted(base.glob("*.wav")):
        fn = wp.name
        make_phase_dispersed(str(wp), str(out / "canary_phase4ms" / fn))
        make_truncated(str(wp), str(out / "canary_trunc" / fn))
        make_slow_paused(str(wp), str(out / "canary_slow" / fn))
    print("[canary_make] Generated 3 synthetic attack canaries cleanly.", flush=True)


if __name__ == "__main__":
    main()
