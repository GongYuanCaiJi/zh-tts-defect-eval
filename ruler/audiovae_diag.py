"""零訓練物理診斷：將擁有者原始錄音直接通過 VoxCPM2 AudioVAE encode -> decode，
量化 AudioVAE 本身會引入多少粗糙度（DW）、包絡調變與感知變化（backlog_id: stable-tts-02）。"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/content/VoxCPM/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from voxcpm.model import VoxCPM2Model

from score_all import analyze_acoustic_single, run_audiobox_gpu, run_urgent_mos_gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wavs = sorted(glob.glob(os.path.join(args.in_dir, "*.wav")))[: args.limit]
    assert wavs, f"No wavs found in {args.in_dir}"

    model = VoxCPM2Model.from_local("/content/VoxCPM2_fp32", optimize=False, training=False, lora_config=None)
    vae = model.audio_vae.to("cuda", dtype=torch.float32).eval()

    orig_paths, recon_paths = [], []
    with torch.no_grad():
        for wp in wavs:
            x, sr = sf.read(wp, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            # 截最長 15s 避免過長
            if len(x) > sr * 15:
                x = x[: sr * 15]
            x16 = signal.resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
            x48_orig = signal.resample_poly(x, 48000, sr).astype(np.float32) if sr != 48000 else x
            t = torch.from_numpy(x16).unsqueeze(0).unsqueeze(0).to("cuda", dtype=torch.float32)
            # AudioVAE V2 encode (16kHz) -> decode (48kHz)
            z = vae.encode(t, 16000)
            y = vae.decode(z).squeeze().float().cpu().numpy()
            bn = os.path.basename(wp)
            op = os.path.join(args.out_dir, f"orig_{bn}")
            rp = os.path.join(args.out_dir, f"vae_{bn}")
            sf.write(op, x48_orig, 48000)
            sf.write(rp, y, 48000)
            orig_paths.append(op)
            recon_paths.append(rp)

    import concurrent.futures
    n_cpu = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_cpu) as ex:
        orig_ac = [r for _, r in ex.map(analyze_acoustic_single, [(os.path.basename(p), p, "測試句子" * 10) for p in orig_paths])]
        recon_ac = [r for _, r in ex.map(analyze_acoustic_single, [(os.path.basename(p), p, "測試句子" * 10) for p in recon_paths])]
    orig_ab = run_audiobox_gpu(orig_paths)
    recon_ab = run_audiobox_gpu(recon_paths)
    um_pair = run_urgent_mos_gpu(recon_paths, orig_paths)

    def med(arr, k):
        vs = [a[k] for a in arr if a.get(k) is not None and np.isfinite(a[k])]
        return round(float(np.median(vs)), 4) if vs else None

    summary = {
        "n_clips": len(wavs),
        "orig_dw_med": med(orig_ac, "dw_med"),
        "vae_dw_med": med(recon_ac, "dw_med"),
        "orig_rough_trig": sum(a.get("rough_trigger", 0) for a in orig_ac),
        "vae_rough_trig": sum(a.get("rough_trigger", 0) for a in recon_ac),
        "orig_mod_f0_p95": med(orig_ac, "mod_f0_p95"),
        "vae_mod_f0_p95": med(recon_ac, "mod_f0_p95"),
        "orig_pq": med(orig_ab, "pq"),
        "vae_pq": med(recon_ab, "pq"),
        "vae_vs_orig_cmos": med(um_pair, "urgent_cmos"),
    }
    with open(os.path.join(args.out_dir, "audiovae_diag.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("AUDIOVAE_DIAG:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
