"""細修自動校準：一格一格試「壓這一格自然度掉多少」，只留下修了不傷自然度的，寫回 voice_profile.json 的 quantile（每格壓到本人哪個百分位）。
換配音模型或換本人參考錄音時重跑一次；平常每支片直接用結果，不用人調。
python calibrate_polish.py <polish.py 資料夾> <模型句子資料夾（稿子同名 .txt 或 jobs.json）> <score.py 路徑> <score 用的 python> <工作資料夾>

單位：類別（4）× 尺度（每格、每句）× 頻段組（300 Hz 以下、300–2000、2000–8000）＝ 24 個。
每個單位從緊到鬆試：壓到本人 p95 → 只壓超過本人 p99 的極端值 → 不壓；取第一個「單獨開時 UTMOS 成對差的平均 ≥ −0.005」的。
（只看平均分數時，少數很響的噴麥修好了也看不出來；所以不傷平均就至少把極端的壓掉。）
全部留下的一起開，平均掉超過 0.01 就先把最傷的 p95 降成 p99（超過 p99＝比本人最響的 1% 還響，先保住修缺陷、再談修形狀）；
都已是 p99 才整個拿掉最傷的。95／99、−0.005、−0.01、先降級再拿掉都是本地規定，主流沒有數字。
已經量過的分數（工作資料夾裡同名 .json）直接沿用，改規則重跑只花一起開的那幾輪。
"""
import glob, json, os, subprocess, sys
import numpy as np
import soundfile as sf

D, SRC, SCORE, PY, W = map(os.path.abspath, sys.argv[1:6])   # score.py 在自己的資料夾跑，路徑都要絕對
sys.path.insert(0, D)
import polish as P

GROUPS = {"低": (0, 1), "中": (2, 3, 4), "高": (5, 6, 7, 8)}
UNITS = [(k, key, g) for k in range(len(P.CLASSES)) for key in ("pct", "spct") for g in GROUPS]
LEVELS, UNIT_MIN, ALL_MIN = (95, 99), -0.005, -0.01
os.makedirs(W, exist_ok=True)
fs = sorted(glob.glob(f"{SRC}/*.wav"))
say = json.load(open(f"{SRC}/say.json"))   # {檔名（不含 .wav）: 稿子}
xs = [(lambda x: x if x.ndim == 1 else x.mean(1))(sf.read(f)[0]) for f in fs]
SR = 48000
e = np.cumsum([0] + [len(x) for x in xs]); blk = np.concatenate(xs)
orig = P.caps


def caps_of(units):
    """{(類, 尺度, 組): 百分位} → 換掉 polish 的 caps（沒列到的格不壓）。"""
    def f(q=P.Q, key="pct", calibrated=True):
        c = np.full((len(P.CLASSES), len(P.BANDS)), np.nan)
        for (k, kk, g), lv in units.items():
            if kk == key:
                c[k, list(GROUPS[g])] = orig(lv, key, False)[k, list(GROUPS[g])]
        return c
    return f


def render(name, units):
    P.caps = caps_of(units)
    y = P.polish(blk, SR, e[:-1]); P.caps = orig
    d = f"{W}/{name}"; os.makedirs(d, exist_ok=True); jobs = []
    for i, f in enumerate(fs):
        b = os.path.basename(f)[:-4]
        sf.write(f"{d}/{b}.wav", y[e[i]:e[i + 1]], SR, subtype="FLOAT"); jobs.append(dict(id=f"{name}|{b}", wav=f"{d}/{b}.wav", say=say[b]))
    return jobs


def score(jobs, tag):
    jf, of = f"{W}/{tag}_jobs.json", f"{W}/{tag}.json"
    if os.path.exists(of) and {j["id"] for j in json.load(open(jf))} == {j["id"] for j in jobs}:
        return {r["id"]: r for r in json.load(open(of))}
    json.dump(jobs, open(jf, "w"), ensure_ascii=False)
    subprocess.run([PY, SCORE, jf, of], check=True, capture_output=True, cwd=os.path.dirname(SCORE))
    return {r["id"]: r for r in json.load(open(of))}


def cost(S, name):
    ids = [os.path.basename(f)[:-4] for f in fs]
    d = np.array([S[f"{name}|{i}"]["utmos"] - S[f"raw|{i}"]["utmos"] for i in ids])
    B = np.random.default_rng(0).integers(0, len(d), (5000, len(d)))
    return float(d.mean()), np.percentile(d[B].mean(1), [2.5, 97.5]).round(4).tolist()


raw = [dict(id=f"raw|{os.path.basename(f)[:-4]}", wav=f, say=say[os.path.basename(f)[:-4]]) for f in fs]
pick, costs, left = {}, {}, list(UNITS)
for lv in LEVELS:
    names = {f"u{i}_{lv}": u for i, u in enumerate(left)}
    S = score(raw + sum((render(n, {u: lv}) for n, u in names.items()), []), f"units{lv}")
    for n, u in names.items():
        c, ci = cost(S, n); costs[u + (lv,)] = c
        print(f"{P.CLASSES[u[0]]:>6} {'每格' if u[1] == 'pct' else '每句'} {u[2]} 壓到 p{lv}：UTMOS {c:+.4f} {ci}")
        if c >= UNIT_MIN:
            pick[u] = lv
    left = [u for u in left if u not in pick]
cost_at = lambda u: costs.get(u + (pick[u],), costs[u + (LEVELS[0],)])   # 降級過的沒單獨量過 p99：用 p95 的（p99 動的是 p95 的子集）
for r in range(len(UNITS) * len(LEVELS)):
    S2 = score(raw + render("all", pick), f"all_r{r}")
    c, ci = cost(S2, "all"); print(f"第 {r} 輪 {len(pick)} 個一起開（p95 {sum(v == 95 for v in pick.values())}）：UTMOS {c:+.4f} {ci}", flush=True)
    if c >= ALL_MIN or not pick:
        break
    tight = [u for u in pick if pick[u] < LEVELS[-1]]
    if tight:
        pick[min(tight, key=cost_at)] = LEVELS[-1]
    else:
        del pick[min(pick, key=cost_at)]
lv = {key: np.full((len(P.CLASSES), len(P.BANDS)), np.nan) for key in ("pct", "spct")}
for (k, key, g), q in pick.items():
    lv[key][k, list(GROUPS[g])] = q
p = json.load(open(P.PROFILE)); p.pop("enabled", None)
p["quantile"] = {key: [[None if np.isnan(v) else int(v) for v in row] for row in m] for key, m in lv.items()}
p["calibration"] = dict(tried=[[P.CLASSES[k], key, g, q, round(c, 4)] for (k, key, g, q), c in costs.items()],
                        kept=[[P.CLASSES[k], key, g, q] for (k, key, g), q in pick.items()], combined_utmos=round(c, 4) if pick else None,
                        rule=f"每單位從 p{LEVELS[0]} 到 p{LEVELS[-1]} 取第一個單獨 ≥ {UNIT_MIN}；一起開 ≥ {ALL_MIN}", sentences=len(fs))
json.dump(p, open(P.PROFILE, "w"), ensure_ascii=False, indent=1)
print("寫回", P.PROFILE, "留下", len(pick), "/", len(UNITS), {q: sum(v == q for v in pick.values()) for q in LEVELS})
