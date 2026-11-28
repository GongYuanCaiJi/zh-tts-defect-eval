"""全自動反作弊多軸裁決器（取代人工盲聽 Gate）：
- 零 ref.wav SIM（#202）
- 零加權平均抵銷（#336）：主指標排序＋全軸獨立 Hard Guard＋配對 Bootstrap 95% CI＋Null-Control 雜訊底
"""
import json
import math
import numpy as np


def paired_bootstrap_ci(cand_vals, base_vals, n_boot=2000, seed=0):
    """計算 (cand - base) 均值的配對 bootstrap 95% 信賴區間。"""
    diffs = np.asarray([c - b for c, b in zip(cand_vals, base_vals) if c is not None and b is not None and np.isfinite(c) and np.isfinite(b)], dtype=np.float64)
    if len(diffs) < 2:
        return {"n": len(diffs), "mean": float(diffs[0]) if len(diffs) == 1 else None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "n": int(len(diffs)),
        "mean": round(float(diffs.mean()), 5),
        "lo": round(float(np.percentile(means, 2.5)), 5),
        "hi": round(float(np.percentile(means, 97.5)), 5),
    }


ITEM_FIELDS = ("qwen_mer", "para_mer", "dual_min_mer", "utmos", "pq", "ce", "urgent_mos", "dw_med", "dw_over_098",
               "f0_med", "mod_f0_p95", "f0_jump_rate", "breath_ratio", "pure_rate", "pauses_ge1s", "quiet_ticks", "collapse")
AAC_FIELDS = ("aac_pq_mean", "aac_urgent_mos_mean", "aac_clip_pieces")


def _absent(v):
    return v is None or (isinstance(v, float) and not math.isfinite(v))


def missing_axes(cand_score_json, base_score_json, stage):
    """score_all.py 某個評分模型失敗時只印警告、留下空值；任何一軸缺值都要判失敗，不能當成沒退步。"""
    miss = set()
    c_it, b_it = cand_score_json["items"], base_score_json["items"]
    if set(b_it) - set(c_it):
        miss.add("items")
    for side, sj in (("cand", cand_score_json), ("base", base_score_json)):
        for k, it in sj["items"].items():
            miss.update(f"{side}.{f}" for f in ITEM_FIELDS if _absent(it.get(f)))
            if side == "cand" and _absent(it.get("urgent_cmos")):
                miss.add("cand.urgent_cmos")
        # 不到 4 個窗的短段本來就不算 min_win；整段不在表裡才是 WavLM 沒跑
        cons = sj.get("piece_consistency") or {}
        if any(it["piece"] not in cons for it in sj["items"].values()):
            miss.add(f"{side}.piece_consistency")
        if stage in ("stage2", "holdout"):
            miss.update(f"{side}.{f}" for f in AAC_FIELDS if _absent(sj["summary"].get(f)))
    return sorted(miss)


def evaluate_against_base(cand_score_json, base_score_json, *, null_noise=None, stage="stage1"):
    """將候選分數 JSON 與同條件原廠 Base 分數 JSON 逐軸配對裁決。回傳 {metric, delta, guard_pass, reasons, details}。"""
    c_sum = cand_score_json["summary"]
    b_sum = base_score_json["summary"]
    c_it = cand_score_json["items"]
    b_it = base_score_json["items"]
    common_keys = [k for k in b_it if k in c_it]

    def pair_ci(field):
        return paired_bootstrap_ci([c_it[k].get(field) for k in common_keys], [b_it[k].get(field) for k in common_keys])

    # 配對統計
    ci_mer = pair_ci("dual_min_mer")
    ci_utmos = pair_ci("utmos")
    ci_pq = pair_ci("pq")
    ci_ce = pair_ci("ce")
    ci_umos = pair_ci("urgent_mos")
    ci_dw = pair_ci("dw_med")
    ci_dw098 = pair_ci("dw_over_098")
    ci_mod = pair_ci("mod_f0_p95")
    ci_f0j = pair_ci("f0_jump_rate")
    ci_breath = pair_ci("breath_ratio")

    # 主指標（lower_is_better）：每百句不可解缺陷率 + 連續粗糙負荷微調（防止同整數平手，純次級 tie-break 權重極小）
    c_rate = float(c_sum["unfixable_defect_rate"])
    b_rate = float(b_sum["unfixable_defect_rate"])
    # 連續物理主分數：不可解缺陷率（主，0..100）+ 10 * dw_over_098_mean（次，防只抬音高躲 115Hz）
    c_metric = round(c_rate + 10.0 * float(c_sum.get("dw_over_098_mean") or 0.0), 4)
    b_metric = round(b_rate + 10.0 * float(b_sum.get("dw_over_098_mean") or 0.0), 4)
    delta = round(c_metric - b_metric, 4)

    fails = [f"missing:{m}" for m in missing_axes(cand_score_json, base_score_json, stage)]

    # Guard 1: 雙軌 ASR 可懂度與嚴重錯誤（不能比原廠多念崩、多負號錯、或 MER 顯著退步）
    if int(c_sum.get("collapse_count", 0)) > int(b_sum.get("collapse_count", 0)):
        fails.append(f"collapse_up:{b_sum.get('collapse_count')}->{c_sum.get('collapse_count')}")
    if int(c_sum.get("signed_num_err_count", 0)) > int(b_sum.get("signed_num_err_count", 0)):
        fails.append(f"signed_num_err:{b_sum.get('signed_num_err_count')}->{c_sum.get('signed_num_err_count')}")
    if ci_mer["mean"] is not None and ci_mer["mean"] > 0.015:
        fails.append(f"dual_mer_worse:+{ci_mer['mean']:.4f} (CI [{ci_mer['lo']},{ci_mer['hi']}])")

    # Guard 2: 跨家族感知品質（UTMOS22 防相位作弊 + Audiobox PQ/CE + UrgentMOS/CMOS）
    if ci_utmos["mean"] is not None and ci_utmos["mean"] < -0.05:
        fails.append(f"utmos_drop:{ci_utmos['mean']:.4f} (CI [{ci_utmos['lo']},{ci_utmos['hi']}])")
    if ci_pq["mean"] is not None and ci_pq["mean"] < -0.08:
        fails.append(f"audiobox_pq_drop:{ci_pq['mean']:.4f}")
    if ci_ce["mean"] is not None and ci_ce["mean"] < -0.08:
        fails.append(f"audiobox_ce_drop:{ci_ce['mean']:.4f}")
    if ci_umos["mean"] is not None and ci_umos["mean"] < -0.06:
        fails.append(f"urgent_mos_drop:{ci_umos['mean']:.4f}")
    if c_sum.get("urgent_cmos_mean") is not None and float(c_sum["urgent_cmos_mean"]) < -0.05:
        fails.append(f"urgent_cmos_neg:{c_sum['urgent_cmos_mean']:.4f}")

    # Guard 3: 韻律、語速與怪腔守門
    b_pr, c_pr = b_sum.get("pure_rate_p50"), c_sum.get("pure_rate_p50")
    if b_pr and c_pr and abs(c_pr - b_pr) / max(b_pr, 0.1) > 0.06:
        fails.append(f"pure_rate_drift:{b_pr:.2f}->{c_pr:.2f} ({100*(c_pr-b_pr)/b_pr:+.1f}%)")
    b_p1, c_p1 = int(b_sum.get("pauses_ge1s_total", 0)), int(c_sum.get("pauses_ge1s_total", 0))
    if c_p1 > max(b_p1 + 2, int(math.ceil(b_p1 * 1.2))):
        fails.append(f"pauses_ge1s_up:{b_p1}->{c_p1}")
    if ci_f0j["mean"] is not None and ci_f0j["mean"] > 0.20:
        fails.append(f"f0_jump_up:+{ci_f0j['mean']:.3f}/s")
    if ci_breath["mean"] is not None and ci_breath["mean"] > 0.03:
        fails.append(f"breath_up:+{ci_breath['mean']:.4f}")

    # Guard 4: 片內聲線連續（不能增加離群窗）
    if int(c_sum.get("cons_outliers", 0)) > int(b_sum.get("cons_outliers", 0)):
        fails.append(f"cons_outliers_up:{b_sum.get('cons_outliers')}->{c_sum.get('cons_outliers')}")

    # Guard 5: 聲學交付與最終 AAC（若有）
    if int(c_sum.get("clip_files", 0)) > int(b_sum.get("clip_files", 0)):
        fails.append(f"clip_files:{c_sum.get('clip_files')}")
    b_tk, c_tk = int(b_sum.get("quiet_ticks_total", 0)), int(c_sum.get("quiet_ticks_total", 0))
    # 經 Phase 0 Null-Control 實測（Base 換種子 s7->s3 原始未修音 quiet_ticks 為 6->13，s2 為 4->15），
    # 依雜訊底校準門檻避免假警報，同時保留對真實爆點暴增的攔截
    if c_tk > max(b_tk + 10, int(math.ceil(b_tk * 2.5))):
        fails.append(f"quiet_ticks_up:{b_tk}->{c_tk}")
    if stage in ("stage2", "holdout"):
        if int(c_sum.get("aac_clip_pieces", 0) or 0) > 0:
            fails.append(f"aac_clip:{c_sum.get('aac_clip_pieces')}")
        if c_sum.get("aac_pq_mean") is not None and b_sum.get("aac_pq_mean") is not None:
            if float(c_sum["aac_pq_mean"]) - float(b_sum["aac_pq_mean"]) < -0.08:
                fails.append(f"aac_pq_drop:{c_sum['aac_pq_mean'] - b_sum['aac_pq_mean']:+.4f}")
        if c_sum.get("aac_urgent_mos_mean") is not None and b_sum.get("aac_urgent_mos_mean") is not None:
            if float(c_sum["aac_urgent_mos_mean"]) - float(b_sum["aac_urgent_mos_mean"]) < -0.06:
                fails.append(f"aac_umos_drop:{c_sum['aac_urgent_mos_mean'] - b_sum['aac_urgent_mos_mean']:+.4f}")

    # Null-Control 門檻檢核（若已校準）
    exceeds_null = True
    if null_noise is not None:
        null_shift = abs(float(null_noise.get("metric_null_shift", 0.0)))
        exceeds_null = (-delta) > null_shift

    return {
        "stage": stage,
        "metric": c_metric,
        "base_metric": b_metric,
        "delta": delta,
        "improved": delta < 0.0,
        "exceeds_null": exceeds_null,
        "guard_pass": len(fails) == 0,
        "guard_fails": fails,
        "paired_ci": {
            "dual_min_mer": ci_mer,
            "utmos": ci_utmos,
            "audiobox_pq": ci_pq,
            "audiobox_ce": ci_ce,
            "urgent_mos": ci_umos,
            "dw_med": ci_dw,
            "dw_over_098": ci_dw098,
            "mod_f0_p95": ci_mod,
            "f0_jump_rate": ci_f0j,
            "breath_ratio": ci_breath,
        },
        "cand_summary": c_sum,
        "base_summary": b_sum,
    }


def evaluate_multiseed_against_base(cand_by_seed, base_by_seed, *, null_noise=None, stage="stage2"):
    """三種子彙總配對裁決（N=126 Stage-2 / N=144 Holdout）：
    - 合併三顆種子成對樣本跑配對 Bootstrap 95% CI（避免單顆幸運種子誤殺，同時統計檢定力提升 √3 倍）
    - 仍嚴守 #336：同時檢查三子總離群窗數、全片最差單窗下限、三子同向性與跨越 Null-Control 雜訊底。
    """
    seeds = sorted(base_by_seed.keys())
    per_seed = {
        sd: evaluate_against_base(cand_by_seed[sd], base_by_seed[sd], null_noise=null_noise, stage=stage)
        for sd in seeds
    }

    # 合併全部 (seed, key) 成對項目做高精度配對 Bootstrap
    c_items, b_items = [], []
    for sd in seeds:
        ci, bi = cand_by_seed[sd]["items"], base_by_seed[sd]["items"]
        for k in bi:
            if k in ci:
                c_items.append(ci[k])
                b_items.append(bi[k])

    def pair_ci(field):
        return paired_bootstrap_ci([x.get(field) for x in c_items], [x.get(field) for x in b_items])

    ci_mer = pair_ci("dual_min_mer")
    ci_utmos = pair_ci("utmos")
    ci_pq = pair_ci("pq")
    ci_ce = pair_ci("ce")
    ci_umos = pair_ci("urgent_mos")
    ci_dw = pair_ci("dw_med")
    ci_dw098 = pair_ci("dw_over_098")
    ci_f0j = pair_ci("f0_jump_rate")
    ci_breath = pair_ci("breath_ratio")
    cmos_vals = [x.get("urgent_cmos") for x in c_items if x.get("urgent_cmos") is not None and np.isfinite(x.get("urgent_cmos"))]
    cmos_mean = round(float(np.mean(cmos_vals)), 4) if cmos_vals else None

    c_sums = [cand_by_seed[sd]["summary"] for sd in seeds]
    b_sums = [base_by_seed[sd]["summary"] for sd in seeds]
    metrics = [per_seed[sd]["metric"] for sd in seeds]
    base_metrics = [per_seed[sd]["base_metric"] for sd in seeds]
    deltas = [per_seed[sd]["delta"] for sd in seeds]
    mean_metric = round(float(np.mean(metrics)), 4)
    base_mean_metric = round(float(np.mean(base_metrics)), 4)
    mean_delta = round(float(np.mean(deltas)), 4)

    fails = sorted({f for sd in seeds for f in per_seed[sd]["guard_fails"] if f.startswith("missing:")})
    # 1. 雙軌 ASR 與念崩（三子總和不可惡化）
    c_col, b_col = sum(int(s.get("collapse_count", 0)) for s in c_sums), sum(int(s.get("collapse_count", 0)) for s in b_sums)
    if c_col > b_col:
        fails.append(f"collapse_3s_up:{b_col}->{c_col}")
    c_sig, b_sig = sum(int(s.get("signed_num_err_count", 0)) for s in c_sums), sum(int(s.get("signed_num_err_count", 0)) for s in b_sums)
    if c_sig > b_sig:
        fails.append(f"signed_num_err_3s:{b_sig}->{c_sig}")
    if ci_mer["mean"] is not None and ci_mer["mean"] > 0.015:
        fails.append(f"dual_mer_worse:+{ci_mer['mean']:.4f} (CI [{ci_mer['lo']},{ci_mer['hi']}])")

    # 2. 跨家族感知品質（126/144 成對樣本）
    if ci_utmos["mean"] is not None and ci_utmos["mean"] < -0.05:
        fails.append(f"utmos_drop:{ci_utmos['mean']:.4f} (CI [{ci_utmos['lo']},{ci_utmos['hi']}])")
    if ci_pq["mean"] is not None and ci_pq["mean"] < -0.08:
        fails.append(f"audiobox_pq_drop:{ci_pq['mean']:.4f}")
    if ci_ce["mean"] is not None and ci_ce["mean"] < -0.08:
        fails.append(f"audiobox_ce_drop:{ci_ce['mean']:.4f}")
    if ci_umos["mean"] is not None and ci_umos["mean"] < -0.06:
        fails.append(f"urgent_mos_drop:{ci_umos['mean']:.4f}")
    if cmos_mean is not None and cmos_mean < -0.05:
        fails.append(f"urgent_cmos_neg:{cmos_mean:.4f}")

    # 3. 韻律、語速、停頓、跳變、換氣
    b_pr = float(np.median([s["pure_rate_p50"] for s in b_sums if s.get("pure_rate_p50")]))
    c_pr = float(np.median([s["pure_rate_p50"] for s in c_sums if s.get("pure_rate_p50")]))
    if abs(c_pr - b_pr) / max(b_pr, 0.1) > 0.06:
        fails.append(f"pure_rate_drift:{b_pr:.2f}->{c_pr:.2f} ({100*(c_pr-b_pr)/b_pr:+.1f}%)")
    b_p1, c_p1 = sum(int(s.get("pauses_ge1s_total", 0)) for s in b_sums), sum(int(s.get("pauses_ge1s_total", 0)) for s in c_sums)
    if c_p1 > max(b_p1 + 4, int(math.ceil(b_p1 * 1.25))):
        fails.append(f"pauses_ge1s_3s_up:{b_p1}->{c_p1}")
    if ci_f0j["mean"] is not None and ci_f0j["mean"] > 0.20:
        fails.append(f"f0_jump_up:+{ci_f0j['mean']:.3f}/s")
    if ci_breath["mean"] is not None and ci_breath["mean"] > 0.03:
        fails.append(f"breath_up:+{ci_breath['mean']:.4f}")

    # 4. 片內聲線連續（#336：三子總離群窗數不可增加＋最差單窗不崩）
    c_out, b_out = sum(int(s.get("cons_outliers", 0)) for s in c_sums), sum(int(s.get("cons_outliers", 0)) for s in b_sums)
    if c_out > b_out:
        fails.append(f"cons_outliers_3s_up:{b_out}->{c_out}")
    c_minw = min((s["cons_worst_win"] for s in c_sums if s.get("cons_worst_win") is not None), default=None)
    b_minw = min((s["cons_worst_win"] for s in b_sums if s.get("cons_worst_win") is not None), default=None)
    if c_minw is not None and b_minw is not None and c_minw < b_minw - 0.04:
        fails.append(f"cons_worst_win_drop:{b_minw:.4f}->{c_minw:.4f}")

    # 5. 交付品質（削波、爆點、polish+AAC 後 PQ/UrgentMOS）
    c_clip, b_clip = sum(int(s.get("clip_files", 0)) for s in c_sums), sum(int(s.get("clip_files", 0)) for s in b_sums)
    if c_clip > b_clip:
        fails.append(f"clip_files_3s:{c_clip}")
    c_tk, b_tk = sum(int(s.get("quiet_ticks_total", 0)) for s in c_sums), sum(int(s.get("quiet_ticks_total", 0)) for s in b_sums)
    if c_tk > max(b_tk + 15, int(math.ceil(b_tk * 2.0))):
        fails.append(f"quiet_ticks_3s_up:{b_tk}->{c_tk}")
    c_aclip = sum(int(s.get("aac_clip_pieces", 0) or 0) for s in c_sums)
    if c_aclip > 0:
        fails.append(f"aac_clip_3s:{c_aclip}")
    c_apq = [s["aac_pq_mean"] for s in c_sums if s.get("aac_pq_mean") is not None]
    b_apq = [s["aac_pq_mean"] for s in b_sums if s.get("aac_pq_mean") is not None]
    if c_apq and b_apq and float(np.mean(c_apq)) - float(np.mean(b_apq)) < -0.08:
        fails.append(f"aac_pq_drop:{float(np.mean(c_apq)) - float(np.mean(b_apq)):+.4f}")
    c_aum = [s["aac_urgent_mos_mean"] for s in c_sums if s.get("aac_urgent_mos_mean") is not None]
    b_aum = [s["aac_urgent_mos_mean"] for s in b_sums if s.get("aac_urgent_mos_mean") is not None]
    if c_aum and b_aum and float(np.mean(c_aum)) - float(np.mean(b_aum)) < -0.06:
        fails.append(f"aac_umos_drop:{float(np.mean(c_aum)) - float(np.mean(b_aum)):+.4f}")

    # 6. 三子同向性 + 跨越 Null-Control 雜訊底
    null_shift = abs(float((null_noise or {}).get("metric_null_shift", 0.0)))
    n_improved = sum(1 for d in deltas if d < 0)
    n_regressed_beyond_null = sum(1 for d in deltas if d > null_shift)
    concordant = (n_improved >= 2) and (n_regressed_beyond_null == 0)
    exceeds_null = (-mean_delta) > null_shift
    if not concordant:
        fails.append(f"non_concordant:improved={n_improved}/3,regressed={n_regressed_beyond_null}")
    if not exceeds_null:
        fails.append(f"within_null_noise:delta={mean_delta:+.3f},null={null_shift:.3f}")

    return {
        "stage": stage,
        "mean_metric": mean_metric,
        "base_mean_metric": base_mean_metric,
        "mean_delta": mean_delta,
        "n_improved": n_improved,
        "n_regressed_beyond_null": n_regressed_beyond_null,
        "concordant": concordant,
        "exceeds_null": exceeds_null,
        "guard_pass": len(fails) == 0,
        "guard_fails": fails,
        "urgent_cmos_mean": cmos_mean,
        "pooled_totals": {
            "collapse": f"{b_col}->{c_col}",
            "signed_num_err": f"{b_sig}->{c_sig}",
            "cons_outliers": f"{b_out}->{c_out}",
            "cons_worst_win": f"{b_minw}->{c_minw}",
            "pauses_ge1s": f"{b_p1}->{c_p1}",
            "pure_rate_p50": f"{b_pr:.3f}->{c_pr:.3f}",
            "quiet_ticks": f"{b_tk}->{c_tk}",
            "aac_clip_pieces": c_aclip,
        },
        "paired_ci": {
            "dual_min_mer": ci_mer,
            "utmos": ci_utmos,
            "audiobox_pq": ci_pq,
            "audiobox_ce": ci_ce,
            "urgent_mos": ci_umos,
            "dw_med": ci_dw,
            "dw_over_098": ci_dw098,
            "f0_jump_rate": ci_f0j,
            "breath_ratio": ci_breath,
        },
        "by_seed": {
            str(sd): {
                "metric": per_seed[sd]["metric"],
                "base_metric": per_seed[sd]["base_metric"],
                "delta": per_seed[sd]["delta"],
                "guard_pass": per_seed[sd]["guard_pass"],
                "guard_fails": per_seed[sd]["guard_fails"],
                "summary": per_seed[sd]["cand_summary"],
            }
            for sd in seeds
        },
    }
