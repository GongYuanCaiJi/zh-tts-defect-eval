import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_opt as j

ITEM = {"piece": "p", "qwen_mer": 0.02, "para_mer": 0.03, "f0_med": 110.0, "mod_f0_p95": 0.2, "dual_min_mer": 0.02, "utmos": 3.4, "pq": 7.5, "ce": 5.5, "urgent_mos": 4.4,
        "urgent_cmos": 0.0, "dw_med": 0.6, "dw_over_098": 0.3, "f0_jump_rate": 0.1, "breath_ratio": 0.01,
        "pure_rate": 4.7, "pauses_ge1s": 0, "quiet_ticks": 0, "collapse": 0}
SUMMARY = {"unfixable_defect_rate": 10.0, "dw_over_098_mean": 0.3, "pure_rate_p50": 4.7,
           "aac_pq_mean": 7.4, "aac_urgent_mos_mean": 4.3, "aac_clip_pieces": 0}


def score():
    return {"summary": dict(SUMMARY), "piece_consistency": {"p": {"min_win": 0.9, "outliers": 0}},
            "items": {f"k{i}": dict(ITEM) for i in range(3)}}


def missing(cand, base=None, stage="stage2"):
    return [f for f in j.evaluate_against_base(cand, base or score(), stage=stage)["guard_fails"] if f.startswith("missing:")]


def test_complete_scores_pass():
    assert missing(score()) == []


def test_wavlm_failure_fails():
    c = score()
    c["piece_consistency"] = {}
    for it in c["items"].values():
        it["utmos"] = None
    assert missing(c) == ["missing:cand.piece_consistency", "missing:cand.utmos"]


def test_short_piece_without_min_win_is_not_missing():
    c = score()
    c["piece_consistency"]["p"] = {"n_windows": 3, "min_win": None, "outliers": 0}
    assert missing(c) == []


def test_missing_item_or_nan_or_aac_fails():
    c = score()
    del c["items"]["k0"]
    c["items"]["k1"]["pq"] = float("nan")
    del c["summary"]["aac_urgent_mos_mean"]
    assert missing(c) == ["missing:cand.aac_urgent_mos_mean", "missing:cand.pq", "missing:items"]
    assert "missing:cand.aac_urgent_mos_mean" not in missing(c, stage="stage1")


def test_multiseed_carries_missing():
    c = {s: score() for s in (3, 5, 7)}
    b = {s: score() for s in (3, 5, 7)}
    c[5] = copy.deepcopy(c[5])
    c[5]["items"]["k0"]["urgent_cmos"] = None
    fails = j.evaluate_multiseed_against_base(c, b, stage="holdout")["guard_fails"]
    assert "missing:cand.urgent_cmos" in fails


def test_one_asr_track_or_pitch_missing_fails():
    c = score()
    c["items"]["k0"]["qwen_mer"] = None
    c["items"]["k1"]["f0_med"] = None
    assert missing(c, stage="stage1") == ["missing:cand.f0_med", "missing:cand.qwen_mer"]
