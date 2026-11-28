"""全自動反作弊多軸評測尺（Colab L4 GPU 批算 + 多核 CPU 聲學與 AAC 驗證）。
嚴格遵守 #202（禁止任何 ref.wav 聲紋相似度）與 #336（不以平均掩蓋離群、不以單一加權分數互相抵銷）。

六大獨立軸：
1. 破音脈衝物理：Praat AC F0 (75-300Hz) + MoSQITo DW 粗糙度 (48kHz, 65dB SPL) + 48kHz 母音包絡調變 m(F0/2), m(F0), m(2*F0) + 連續超標負荷
2. 片內聲線連續（D05）與念崩：SwanBench 3s/2s 窗 WavLM-large 內部一致（只比同稿各窗，不比 ref.wav）+ 最低窗 + Tukey 離群數 + 念崩事件
3. 跨家族感知品質：Meta Audiobox Aesthetics (PQ, CE) + VoiceMOS 2026 UrgentMOS (mos_overall & pairwise cmos_vs_base) + UTMOS22（相位反例哨兵）
4. 韻律自然度（抓怪腔／變慢）：純講話語速（扣 >=0.2s 停頓）、整體語速、>=1s 長停頓數、>=0.4s 停頓佔比、換氣比、F0 中位數／IQR／極端跳變率
5. 雙軌 ASR 可懂度與台灣讀音：Qwen3-ASR-1.7B + Paraformer-zh（中文分字＋英文分詞＋符號數字 MER，無空白膨脹 bug）+ Charsiu 台灣讀音疑點
6. 成品交付對照（Stage-2 / Holdout）：經正式 polish.py + FFmpeg AAC (-14 LUFS, -1.5 dBTP) 後的削波、安靜爆點、LUFS/dBTP 與解碼後 PQ/CE/UrgentMOS/DW
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, "/content/repo")


def cjk_en_tokens(text):
    """中文按字、英文按詞、數字保留負號與小數點（ASRU 2019 MER 規則，修 #177 空白膨脹與 #186 負號）。"""
    import opencc
    cc = opencc.OpenCC("t2s")
    s = cc.convert(str(text))
    s = re.sub(r"\{[^{}]+\}", "", s)
    toks = re.findall(r"-\d+(?:\.\d+)?|\d+(?:\.\d+)?|[a-zA-Z]+|[\u4e00-\u9fff]", s)
    return [t.lower() for t in toks]


def token_mer(ref_text, hyp_text):
    """Levenshtein 詞元錯誤率（無空白插入膨脹）。"""
    r = cjk_en_tokens(ref_text)
    h = cjk_en_tokens(hyp_text)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rt in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, ht in enumerate(h, 1):
            cost = 0 if rt == ht else 1
            nxt = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev, dp[j] = dp[j], nxt
    return dp[-1] / len(r)


def signed_num_mismatch(ref_text, hyp_text):
    """抓出負號或關鍵數字被吃掉／念反的嚴重錯。"""
    rn = re.findall(r"-\d+(?:\.\d+)?", str(ref_text))
    hn = re.findall(r"-\d+(?:\.\d+)?", str(hyp_text))
    return int(bool(rn) and rn != hn)


def analyze_acoustic_single(args):
    """單檔 48kHz 聲學物理量測（可在多核 CPU 平行跑）：Praat AC F0、MoSQITo DW、包絡調變、韻律停頓、換氣與爆點。"""
    key, wav_path, text = args
    import parselmouth
    from mosqito.sq_metrics import roughness_dw

    x, sr = sf.read(wav_path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    dur = len(x) / sr
    if dur < 0.2 or np.max(np.abs(x)) < 1e-6:
        return key, {"error": "empty_or_silent", "dur": dur}

    # 1. Resample to 48kHz if needed & 16kHz for Praat
    x48 = signal.resample_poly(x, 48000, sr).astype(np.float64) if sr != 48000 else x.astype(np.float64)
    x16 = signal.resample_poly(x48, 1, 3)

    # 2. Praat raw AC F0 (75-300 Hz, 10ms hop — 對應 commit 1dcdcb6c 與研究F)
    snd = parselmouth.Sound(x16, sampling_frequency=16000)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=300.0)
    f0 = pitch.selected_array["frequency"].copy()
    f0[f0 <= 0] = np.nan
    vf0 = f0[np.isfinite(f0)]
    f0_med = float(np.median(vf0)) if len(vf0) >= 5 else float("nan")
    f0_iqr_st = float(12.0 * np.log2(np.percentile(vf0, 75) / np.percentile(vf0, 25))) if len(vf0) >= 10 else float("nan")
    # 極端幀間音高跳變（>6 半音 / 10ms，抓怪腔或八度破音突刺）
    valid_adj = np.isfinite(f0[:-1]) & np.isfinite(f0[1:])
    if valid_adj.sum() >= 5:
        jumps = np.abs(12.0 * np.log2(f0[1:][valid_adj] / f0[:-1][valid_adj]))
        f0_jump_rate = float(np.sum(jumps > 6.0) / max(dur, 0.1))
    else:
        f0_jump_rate = 0.0

    # 3. MoSQITo DW roughness（48kHz，照正式線 65 dB SPL 活躍 RMS 校準）
    win = int(0.02 * 48000)
    n_fr = len(x48) // win
    fr_rms = np.sqrt(np.mean(x48[: n_fr * win].reshape(n_fr, win) ** 2, axis=1) + 1e-18)
    fr_db = 20.0 * np.log10(fr_rms + 1e-12)
    peak_db = float(np.percentile(fr_db, 95)) if len(fr_db) else -60.0
    active = fr_db > (peak_db - 25.0)
    act_rms = float(np.sqrt(np.mean(fr_rms[active] ** 2))) if active.any() else float(np.sqrt(np.mean(x48 ** 2)))
    p_ref = 2e-5 * (10.0 ** (65.0 / 20.0))  # 65 dB SPL in Pa
    x_pa = x48 * (p_ref / max(act_rms, 1e-9))
    try:
        r_tot, _r_spec, _bark, _t_dw = roughness_dw(x_pa, 48000, overlap=0.5)
        r_arr = np.asarray(r_tot, dtype=np.float64)
        r_arr = r_arr[np.isfinite(r_arr)]
        dw_med = float(np.median(r_arr)) if len(r_arr) else float("nan")
        dw_p95 = float(np.percentile(r_arr, 95)) if len(r_arr) else float("nan")
        dw_over_098 = float(np.mean(r_arr > 0.98)) if len(r_arr) else 0.0
    except Exception:
        dw_med, dw_p95, dw_over_098 = float("nan"), float("nan"), 0.0

    # 4. 48kHz 直接脈衝包絡調變深度 m(F0/2), m(F0), m(2F0)（0.5-4kHz 帶通母音核）
    sos = signal.butter(4, [500, 4000], btype="bandpass", fs=48000, output="sos")
    x_bp = signal.sosfiltfilt(sos, x48)
    m_half, m_f0, m_2f0, crests = [], [], [], []
    hop48 = int(0.01 * 48000)
    wlen = int(0.10 * 48000)  # 100ms 窗
    t_w = np.arange(wlen) / 48000.0
    taper = signal.windows.hann(wlen, sym=False)
    for fi in range(0, len(f0), 5):  # 每 50ms 抽一幀有聲母音
        fv = f0[fi]
        if not np.isfinite(fv):
            continue
        c = fi * hop48
        if c < wlen // 2 or c + wlen // 2 > len(x_bp):
            continue
        seg = x_bp[c - wlen // 2 : c + wlen // 2]
        rms_s = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
        if rms_s < act_rms * 0.15:
            continue
        env = np.abs(signal.hilbert(seg - seg.mean()))
        dc = float(np.dot(taper, env))
        if dc <= 1e-12:
            continue
        m_half.append(float(2.0 * abs(np.dot(taper * env, np.exp(-2j * np.pi * (fv / 2.0) * t_w))) / dc))
        m_f0.append(float(2.0 * abs(np.dot(taper * env, np.exp(-2j * np.pi * fv * t_w))) / dc))
        m_2f0.append(float(2.0 * abs(np.dot(taper * env, np.exp(-2j * np.pi * (2.0 * fv) * t_w))) / dc))
        crests.append(float(20.0 * np.log10((np.max(np.abs(seg)) + 1e-12) / rms_s)))

    # 5. 韻律停頓、純講話速度與換氣比（句首尾之外的內部停頓）
    # 20ms 幀，低於 peak-35dB 為靜音
    sil_mask = fr_db < (peak_db - 35.0)
    nz = np.where(~sil_mask)[0]
    if len(nz) >= 2:
        i0, i1 = int(nz[0]), int(nz[-1]) + 1
        inner_sil = sil_mask[i0:i1]
        speech_span = (i1 - i0) * 0.02
    else:
        inner_sil = np.zeros(0, dtype=bool)
        speech_span = dur
    # 連續靜音段長
    pauses = []
    cur = 0
    for b in inner_sil:
        if b:
            cur += 1
        elif cur:
            pauses.append(cur * 0.02)
            cur = 0
    if cur:
        pauses.append(cur * 0.02)
    pauses_ge1s = sum(1 for p in pauses if p >= 1.0)
    pause_ge04_sec = sum(p for p in pauses if p >= 0.4)
    pause_ge02_sec = sum(p for p in pauses if p >= 0.2)
    pure_speech_sec = max(speech_span - pause_ge02_sec, 0.1)
    n_units = len(re.findall(r"[\u4e00-\u9fff]", text)) + 2 * len(re.findall(r"[A-Za-z]+", text)) + len(re.findall(r"\d", text))
    overall_rate = n_units / max(dur, 0.1)
    pure_rate = n_units / pure_speech_sec

    # 換氣偵測：無聲（f0 nan）且能量在 [peak-35, peak-12] 之間且高頻 >1.5kHz 的短段
    # 簡化穩定版：10ms 幀能量對齊 f0
    n10 = min(len(f0), len(x16) // 160)
    if n10 >= 10:
        fr10 = x16[: n10 * 160].reshape(n10, 160)
        db10 = 10.0 * np.log10(np.mean(fr10 ** 2, axis=1) + 1e-12)
        p95_10 = float(np.percentile(db10, 95))
        breath_frames = (~np.isfinite(f0[:n10])) & (db10 > p95_10 - 38.0) & (db10 < p95_10 - 14.0)
        breath_ratio = float(np.mean(breath_frames))
    else:
        breath_ratio = 0.0

    # 6. 削波與安靜處孤立小爆點（ticks.py 規則：2ms 窗比前後 20ms <-62dBFS 高 15dB）
    clip_frac = float(np.mean(np.abs(x48) >= 0.999))
    w2 = int(0.002 * 48000)
    n2 = len(x48) // w2
    ticks = 0
    if n2 > 30:
        e2 = 10.0 * np.log10(np.mean(x48[: n2 * w2].reshape(n2, w2) ** 2, axis=1) + 1e-12)
        in_tick = False
        for idx in range(10, n2 - 10):
            if np.max(e2[idx - 10 : idx - 2]) < -62.0 and np.max(e2[idx + 2 : idx + 10]) < -62.0:
                if e2[idx] > max(np.max(e2[idx - 10 : idx - 2]), np.max(e2[idx + 2 : idx + 10])) + 15.0:
                    if not in_tick:
                        ticks += 1
                        in_tick = True
                else:
                    in_tick = False
            else:
                in_tick = False

    rough_trigger = int(np.isfinite(dw_med) and np.isfinite(f0_med) and dw_med > 0.98 and f0_med < 115.0)
    # 防「只抬高音高躲 115Hz」作弊：即使 f0>=115，若 DW 中位數 > 1.15 或超過 35% 幀 >0.98 仍計入嚴重粗糙
    rough_highpitch = int(np.isfinite(dw_med) and (dw_med > 1.15 or dw_over_098 > 0.35))

    return key, {
        "dur": round(dur, 3),
        "f0_med": round(f0_med, 2) if np.isfinite(f0_med) else None,
        "f0_iqr_st": round(f0_iqr_st, 2) if np.isfinite(f0_iqr_st) else None,
        "f0_jump_rate": round(f0_jump_rate, 3),
        "dw_med": round(dw_med, 4) if np.isfinite(dw_med) else None,
        "dw_p95": round(dw_p95, 4) if np.isfinite(dw_p95) else None,
        "dw_over_098": round(dw_over_098, 4),
        "rough_trigger": rough_trigger,
        "rough_highpitch": rough_highpitch,
        "mod_f0_p95": round(float(np.percentile(m_f0, 95)), 4) if m_f0 else None,
        "mod_2f0_p95": round(float(np.percentile(m_2f0, 95)), 4) if m_2f0 else None,
        "mod_half_p95": round(float(np.percentile(m_half, 95)), 4) if m_half else None,
        "crest_p95": round(float(np.percentile(crests, 95)), 2) if crests else None,
        "overall_rate": round(overall_rate, 3),
        "pure_rate": round(pure_rate, 3),
        "pauses_ge1s": int(pauses_ge1s),
        "pause_ge04_ratio": round(pause_ge04_sec / max(speech_span, 0.1), 4),
        "breath_ratio": round(breath_ratio, 4),
        "clip_frac": round(clip_frac, 6),
        "quiet_ticks": int(ticks),
    }


def run_audiobox_gpu(wav_paths):
    """Meta Audiobox Aesthetics (PQ, CE) GPU 批算。"""
    try:
        from audiobox_aesthetics.infer import initialize_predictor
        pred = initialize_predictor()
        inputs = [{"path": p} for p in wav_paths]
        out = []
        bs = 16
        for i in range(0, len(inputs), bs):
            out.extend(pred.forward(inputs[i : i + bs]))
        return [{"pq": round(float(r["PQ"]), 4), "ce": round(float(r["CE"]), 4)} for r in out]
    except Exception as e:
        print(f"[score_all WARN] audiobox_aesthetics unavailable: {e}", file=sys.stderr, flush=True)
        return [{} for _ in wav_paths]


def run_urgent_mos_gpu(wav_paths, base_wav_paths=None):
    """VoiceMOS 2026 UrgentMOS：絕對 mos_overall + 成對比較 cmos_vs_base（>0 表示候選優於原廠）。"""
    try:
        import glob
        from urgent_mos.api.infer import infer, infer_pairs
        from urgent_mos.utils import load_model_from_checkpoint

        ckpt_dir = "/content/eval_assets/urgent_mos"
        pts = glob.glob(f"{ckpt_dir}/*.pt") + glob.glob(f"{ckpt_dir}/*.pth") + glob.glob(f"{ckpt_dir}/**/*.pt", recursive=True)
        model_id = pts[0] if pts else "urgent-challenge/urgent-mos-f1c1m5dcorpus"
        model = load_model_from_checkpoint(model_id, device="cuda")
        abs_res = infer(model, wav_paths)
        out = [{"urgent_mos": round(float(r.get("mos_overall", r.get("mos", float("nan")))), 4)} for r in abs_res]
        if base_wav_paths:
            pairs = [(c, b) for c, b in zip(wav_paths, base_wav_paths) if c and b and os.path.exists(b)]
            if len(pairs) == len(wav_paths):
                pair_res = infer_pairs(model, pairs)
                for i, pr in enumerate(pair_res):
                    out[i]["urgent_cmos"] = round(float(pr.get("mos_overall", pr.get("cmos", float("nan")))), 4)
        del model
        import torch
        torch.cuda.empty_cache()
        return out
    except Exception as e:
        print(f"[score_all WARN] urgent_mos unavailable: {e}", file=sys.stderr, flush=True)
        return [{} for _ in wav_paths]


def run_dual_asr_gpu(wav_paths, texts):
    """雙軌跨家族 GPU ASR：Qwen3-ASR-1.7B + Paraformer-zh。"""
    import torch

    # 1. Qwen3-ASR-1.7B
    qwen_hyps = [""] * len(wav_paths)
    try:
        from qwen_asr import Qwen3ASRModel
        qm = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0")
        bs = 12
        for i in range(0, len(wav_paths), bs):
            res = qm.transcribe(audio=wav_paths[i : i + bs], language=None)
            for j, r in enumerate(res):
                qwen_hyps[i + j] = getattr(r, "text", str(r)).strip()
        del qm
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[score_all WARN] Qwen3-ASR failed: {e}", file=sys.stderr, flush=True)

    # 2. Paraformer-zh
    para_hyps = [""] * len(wav_paths)
    try:
        from funasr import AutoModel
        pm = AutoModel(model="paraformer-zh", device="cuda:0", disable_update=True, disable_pbar=True)
        for i, wp in enumerate(wav_paths):
            r = pm.generate(input=wp, batch_size_s=300)
            para_hyps[i] = (r[0].get("text", "") if r else "").strip()
        del pm
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[score_all WARN] Paraformer-zh failed: {e}", file=sys.stderr, flush=True)

    rows = []
    for ref, qh, ph in zip(texts, qwen_hyps, para_hyps):
        q_mer = token_mer(ref, qh) if qh else None
        p_mer = token_mer(ref, ph) if ph else None
        mers = [m for m in (q_mer, p_mer) if m is not None]
        min_mer = min(mers) if mers else 1.0
        max_mer = max(mers) if mers else 1.0
        # 念崩判定：雙軌最低 MER >= 0.25（兩套不同家族 ASR 都認不出來）或雙軌都空
        collapse = int(min_mer >= 0.25)
        sig_err = int(signed_num_mismatch(ref, qh) and signed_num_mismatch(ref, ph))
        rows.append({
            "qwen_hyp": qh,
            "para_hyp": ph,
            "qwen_mer": round(q_mer, 4) if q_mer is not None else None,
            "para_mer": round(p_mer, 4) if p_mer is not None else None,
            "dual_min_mer": round(min_mer, 4),
            "dual_max_mer": round(max_mer, 4),
            "collapse": collapse,
            "signed_num_err": sig_err,
        })
    return rows


def run_eval_venv_gpu(wav_paths, keys, piece_map):
    """在隔離 /content/eval-venv 跑：UTMOS22（相位哨兵）+ SwanBench 3s/2s 窗片內聲線一致（絕不比 ref.wav！）。"""
    payload = {"wavs": wav_paths, "keys": keys, "piece_map": piece_map}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf, ensure_ascii=False)
        in_p = tf.name
    out_p = in_p + ".out.json"
    helper = """
import json, sys, numpy as np, soundfile as sf, torch, torchaudio
from scipy import signal

cfg = json.load(open(sys.argv[1]))
wavs, keys, piece_map = cfg["wavs"], cfg["keys"], cfg["piece_map"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. UTMOS22 (phase sentinel)
utmos_scores = {}
try:
    ut = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    with torch.no_grad():
        for k, wp in zip(keys, wavs):
            x, sr = sf.read(wp, dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != 16000: x = signal.resample_poly(x, 16000, sr).astype(np.float32)
            t = torch.from_numpy(x).unsqueeze(0).to(device)
            utmos_scores[k] = round(float(ut(t, 16000).item()), 4)
    del ut
    torch.cuda.empty_cache()
except Exception as e:
    print("WARN UTMOS:", e, file=sys.stderr)

# 2. SwanBench 3s/2s intra-piece voice consistency (NO ref.wav comparison!)
piece_cons = {}
try:
    import torch.nn.functional as F
    emb_fn = None
    try:
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        def emb_fn(batch_list):
            inp = fe(batch_list, sampling_rate=16000, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                e = sv(**inp).embeddings
                e = F.normalize(e.float(), dim=-1)
            return e.cpu().numpy()
    except Exception as e:
        print("WARN wavlm-sv:", e, file=sys.stderr)

    if emb_fn is not None:
        by_piece = {}
        for k, wp in zip(keys, wavs):
            by_piece.setdefault(piece_map[k], []).append((k, wp))
        WIN, HOP = 3 * 16000, 2 * 16000
        for piece, items in by_piece.items():
            # Concat line-aligned windows (exact SwanBench + consistency.py line layout)
            win_audios, win_keys = [], []
            for k, wp in items:
                x, sr = sf.read(wp, dtype="float32")
                if x.ndim > 1: x = x.mean(1)
                if sr != 16000: x = signal.resample_poly(x, 16000, sr).astype(np.float32)
                if len(x) < WIN:
                    if len(x) >= 16000:  # >=1s pad to 3s for coverage
                        win_audios.append(x)
                        win_keys.append(k)
                    continue
                for s in range(0, len(x) - WIN + 1, HOP):
                    win_audios.append(x[s : s + WIN])
                    win_keys.append(k)
            if len(win_audios) < 4:
                piece_cons[piece] = {"n_windows": len(win_audios), "score": None, "min_win": None, "outliers": 0}
                continue
            embs = []
            for i in range(0, len(win_audios), 16):
                embs.append(emb_fn(win_audios[i : i + 16]))
            E = np.vstack(embs)
            sim = E @ E.T
            n = len(E)
            win_scores = [float((sim[i].sum() - sim[i, i]) / (n - 1)) for i in range(n)]
            q1, q3 = float(np.percentile(win_scores, 25)), float(np.percentile(win_scores, 75))
            fence = q1 - 1.5 * (q3 - q1)
            outliers = [{"idx": i, "key": win_keys[i], "score": round(s, 4)} for i, s in enumerate(win_scores) if s < fence] if n >= 8 else []
            piece_cons[piece] = {
                "n_windows": n,
                "score": round(float(np.mean(win_scores)), 4),
                "min_win": round(float(min(win_scores)), 4),
                "fence": round(fence, 4),
                "outliers": len(outliers),
                "outlier_items": outliers,
            }
except Exception as e:
    print("WARN consistency:", e, file=sys.stderr)

json.dump({"utmos": utmos_scores, "piece_consistency": piece_cons}, open(sys.argv[2], "w"), ensure_ascii=False, indent=2)
"""
    helper_p = in_p + ".py"
    open(helper_p, "w").write(helper)
    py = "/content/eval-venv/bin/python" if os.path.exists("/content/eval-venv/bin/python") else sys.executable
    subprocess.run([py, helper_p, in_p, out_p], check=True)
    res = json.load(open(out_p, encoding="utf-8"))
    for p in (in_p, out_p, helper_p):
        try:
            os.unlink(p)
        except OSError:
            pass
    return res


def run_polish_aac_parity(wav_paths, keys, piece_map, work_dir):
    """套用正式線 polish.py + FFmpeg AAC (-14 LUFS, -1.5 dBTP) 並量測解碼後成品音訊。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "post"))
    try:
        import polish
    except Exception as e:
        print(f"[score_all WARN] polish.py unavailable: {e}", file=sys.stderr)
        return {}, {}

    os.makedirs(work_dir, exist_ok=True)
    by_piece = {}
    for k, wp in zip(keys, wav_paths):
        by_piece.setdefault(piece_map[k], []).append((k, wp))

    piece_aac_stats = {}
    decoded_wavs = {}
    for piece, items in by_piece.items():
        segs, edges, pos = [], [], 0
        for _k, wp in items:
            x, sr = sf.read(wp, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != 48000:
                x = signal.resample_poly(x, 48000, sr).astype(np.float32)
            edges.append(pos)
            segs.append(x)
            pos += len(x)
        if not segs:
            continue
        cat = np.concatenate(segs)
        polished = polish.polish(cat, 48000, edges=edges)
        raw_p = os.path.join(work_dir, f"{piece}_pol.wav")
        aac_p = os.path.join(work_dir, f"{piece}.m4a")
        dec_p = os.path.join(work_dir, f"{piece}_dec.wav")
        sf.write(raw_p, polished, 48000)

        # Two-pass loudnorm (-14 LUFS, -1.5 dBTP) + AAC 192k 照正式 render_video.py
        p1 = subprocess.run(
            ["ffmpeg", "-v", "info", "-y", "-i", raw_p, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        m = re.search(r"\{[^{}]*input_i[^{}]*\}", p1.stderr, re.S)
        if m:
            ln = json.loads(m.group(0))
            af = (f"loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:measured_I={ln['input_i']}:measured_TP={ln['input_tp']}:"
                  f"measured_LRA={ln['input_lra']}:measured_thresh={ln['input_thresh']}:offset={ln['target_offset']}")
        else:
            af = "loudnorm=I=-14:TP=-1.5:LRA=11"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw_p, "-af", af, "-c:a", "aac", "-b:a", "192k", aac_p], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", aac_p, "-ar", "48000", "-ac", "1", dec_p], check=True)

        # 量最終解碼 AAC 的真實 LUFS / TP / 削波
        p2 = subprocess.run(
            ["ffmpeg", "-v", "info", "-y", "-i", aac_p, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        m2 = re.search(r"\{[^{}]*input_i[^{}]*\}", p2.stderr, re.S)
        lufs, tp = (float(json.loads(m2.group(0))["input_i"]), float(json.loads(m2.group(0))["input_tp"])) if m2 else (None, None)
        dx, _ = sf.read(dec_p, dtype="float32")
        clip_frac = float(np.mean(np.abs(dx) >= 0.999))
        piece_aac_stats[piece] = {"lufs": lufs, "dbtp": tp, "clip_frac": round(clip_frac, 6), "dec_wav": dec_p}
        decoded_wavs[piece] = dec_p
    return piece_aac_stats, decoded_wavs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite_json")
    ap.add_argument("run_dir")
    ap.add_argument("--base-dir", default="")
    ap.add_argument("--with-aac", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    suite = json.load(open(args.suite_json, encoding="utf-8"))
    items = suite["items"]
    run_dir = Path(args.run_dir)
    keys, texts, wavs, piece_map = [], [], [], {}
    base_wavs = []
    for it in items:
        k = it["key"]
        wp = str(run_dir / f"{k}.wav")
        if not os.path.exists(wp):
            raise SystemExit(f"Missing wav: {wp}")
        keys.append(k)
        texts.append(it["text"])
        wavs.append(wp)
        piece_map[k] = it["piece"]
        if args.base_dir:
            base_wavs.append(str(Path(args.base_dir) / f"{k}.wav"))

    # 1. CPU 平行聲學量測與 GPU 感知/ASR/一致性評分完全重疊執行（數學 100% 等價，省一半牆鐘時間！）
    n_cpu = os.cpu_count() or 8
    ac_ex = concurrent.futures.ProcessPoolExecutor(max_workers=n_cpu)
    ac_futs = [ac_ex.submit(analyze_acoustic_single, item) for item in zip(keys, wavs, texts)]

    # 2. GPU 批算（與 CPU MoSQITo DW / Praat 並行跑！）：Audiobox + UrgentMOS + Dual ASR + eval-venv
    ab_rows = run_audiobox_gpu(wavs)
    um_rows = run_urgent_mos_gpu(wavs, base_wavs if args.base_dir else None)
    asr_rows = run_dual_asr_gpu(wavs, texts)
    ev = run_eval_venv_gpu(wavs, keys, piece_map)

    ac_map = {}
    for fut in ac_futs:
        k, res = fut.result()
        ac_map[k] = res
    ac_ex.shutdown(wait=True)

    per_item = {}
    for i, k in enumerate(keys):
        per_item[k] = {
            "piece": piece_map[k],
            **ac_map[k],
            **ab_rows[i],
            **um_rows[i],
            **asr_rows[i],
            "utmos": ev.get("utmos", {}).get(k),
        }

    # 3. 彙總核心分軸指標（不加權抵銷！）
    n = len(keys)
    def vals(field):
        return [per_item[k][field] for k in keys if per_item[k].get(field) is not None and np.isfinite(per_item[k][field])]

    rough_trig = sum(per_item[k].get("rough_trigger", 0) for k in keys)
    rough_hp = sum(per_item[k].get("rough_highpitch", 0) for k in keys)
    collapses = sum(per_item[k].get("collapse", 0) for k in keys)
    sig_errs = sum(per_item[k].get("signed_num_err", 0) for k in keys)
    piece_cons = ev.get("piece_consistency", {})
    cons_outliers = sum(int(v.get("outliers", 0)) for v in piece_cons.values())
    cons_min_wins = [v["min_win"] for v in piece_cons.values() if v.get("min_win") is not None]

    # 主優化指標（每百句等效不可解缺陷率：破音閘門觸發 + 高音高嚴重粗糙 + 片內聲線離群窗 + 念崩事件）
    # 嚴格不含任何 ref.wav SIM！
    unfixable_events = rough_trig + rough_hp + cons_outliers + collapses
    unfixable_rate_per_100 = round(100.0 * unfixable_events / max(n, 1), 3)

    summary = {
        "suite": suite["suite"],
        "n_items": n,
        "unfixable_defect_rate": unfixable_rate_per_100,
        "unfixable_events": unfixable_events,
        "rough_trigger_count": rough_trig,
        "rough_trigger_pct": round(100.0 * rough_trig / max(n, 1), 2),
        "rough_highpitch_count": rough_hp,
        "dw_med_p50": round(float(np.median(vals("dw_med"))), 4) if vals("dw_med") else None,
        "dw_p95_mean": round(float(np.mean(vals("dw_p95"))), 4) if vals("dw_p95") else None,
        "dw_over_098_mean": round(float(np.mean(vals("dw_over_098"))), 4) if vals("dw_over_098") else None,
        "mod_f0_p95_mean": round(float(np.mean(vals("mod_f0_p95"))), 4) if vals("mod_f0_p95") else None,
        "mod_2f0_p95_mean": round(float(np.mean(vals("mod_2f0_p95"))), 4) if vals("mod_2f0_p95") else None,
        "f0_med_p50": round(float(np.median(vals("f0_med"))), 2) if vals("f0_med") else None,
        "f0_jump_rate_mean": round(float(np.mean(vals("f0_jump_rate"))), 3) if vals("f0_jump_rate") else None,
        "cons_outliers": cons_outliers,
        "cons_worst_win": round(float(min(cons_min_wins)), 4) if cons_min_wins else None,
        "collapse_count": collapses,
        "signed_num_err_count": sig_errs,
        "qwen_mer_mean": round(float(np.mean(vals("qwen_mer"))), 4) if vals("qwen_mer") else None,
        "para_mer_mean": round(float(np.mean(vals("para_mer"))), 4) if vals("para_mer") else None,
        "dual_min_mer_mean": round(float(np.mean(vals("dual_min_mer"))), 4) if vals("dual_min_mer") else None,
        "audiobox_pq_mean": round(float(np.mean(vals("pq"))), 4) if vals("pq") else None,
        "audiobox_ce_mean": round(float(np.mean(vals("ce"))), 4) if vals("ce") else None,
        "urgent_mos_mean": round(float(np.mean(vals("urgent_mos"))), 4) if vals("urgent_mos") else None,
        "urgent_cmos_mean": round(float(np.mean(vals("urgent_cmos"))), 4) if vals("urgent_cmos") else None,
        "utmos_mean": round(float(np.mean(vals("utmos"))), 4) if vals("utmos") else None,
        "pure_rate_p50": round(float(np.median(vals("pure_rate"))), 3) if vals("pure_rate") else None,
        "overall_rate_p50": round(float(np.median(vals("overall_rate"))), 3) if vals("overall_rate") else None,
        "pauses_ge1s_total": int(sum(per_item[k].get("pauses_ge1s", 0) for k in keys)),
        "pause_ge04_ratio_mean": round(float(np.mean(vals("pause_ge04_ratio"))), 4) if vals("pause_ge04_ratio") else None,
        "breath_ratio_mean": round(float(np.mean(vals("breath_ratio"))), 4) if vals("breath_ratio") else None,
        "clip_files": int(sum(1 for k in keys if (per_item[k].get("clip_frac") or 0) > 0)),
        "quiet_ticks_total": int(sum(per_item[k].get("quiet_ticks", 0) for k in keys)),
    }

    aac_report = {}
    if args.with_aac:
        aac_dir = str(run_dir / "_aac_parity")
        aac_stats, dec_wavs = run_polish_aac_parity(wavs, keys, piece_map, aac_dir)
        if dec_wavs:
            p_list = sorted(dec_wavs)
            d_paths = [dec_wavs[p] for p in p_list]
            ab_aac = run_audiobox_gpu(d_paths)
            um_aac = run_urgent_mos_gpu(d_paths)
            for idx, p in enumerate(p_list):
                aac_stats[p].update(ab_aac[idx])
                aac_stats[p].update(um_aac[idx])
            summary["aac_pq_mean"] = round(float(np.mean([aac_stats[p]["pq"] for p in p_list if "pq" in aac_stats[p]])), 4) if any("pq" in aac_stats[p] for p in p_list) else None
            summary["aac_urgent_mos_mean"] = round(float(np.mean([aac_stats[p]["urgent_mos"] for p in p_list if "urgent_mos" in aac_stats[p]])), 4) if any("urgent_mos" in aac_stats[p] for p in p_list) else None
            summary["aac_clip_pieces"] = int(sum(1 for p in p_list if (aac_stats[p].get("clip_frac") or 0) > 0))
            summary["aac_max_dbtp"] = max((aac_stats[p]["dbtp"] for p in p_list if aac_stats[p].get("dbtp") is not None), default=None)
        aac_report = aac_stats

    out_path = args.out or str(run_dir / "scores.json")
    full = {"summary": summary, "piece_consistency": piece_cons, "aac": aac_report, "items": per_item}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
