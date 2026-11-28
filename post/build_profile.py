"""建本人範圍表（post/voice_profile.json，polish.py 讀這份）＋漏洞表。量法就是 polish.features（同一把尺）。
python build_profile.py <polish.py 所在資料夾> <本人錄音資料夾> <模型句子資料夾> <輸出 json>
本人錄音是 Typeless 的 Opus：模型句子也轉一次 Opus 33k 量，兩次的差（每類每頻段、每個百分位）加回上限，扣掉壓縮格式的影響。
本人錄音沒有句子：停頓 ≥ 0.4 秒的地方當句界。本人那格少於 MIN 格就不給上限（不壓）。"""
import glob, json, os, subprocess, sys
import numpy as np
import soundfile as sf

sys.path.insert(0, sys.argv[1])
import polish as P

QS, MIN = (50, 75, 90, 95, 99), 200


def mono(p, sr=48000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", str(sr), "-f", "f64le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float64)


def pause_edges(x, sr):
    H = sr // 100; n = len(x) // H
    lvl = 10 * np.log10((x[:n * H].reshape(n, H) ** 2).mean(1) + 1e-20); q = lvl < np.percentile(lvl, 95) - 40
    e, k = [0], 0
    while k < n:
        if q[k]:
            j = k
            while j < n and q[j]:
                j += 1
            if j - k >= 40 and k > 0 and j < n:
                e.append((k + j) // 2 * H)
            k = j
        k += 1
    return e


def collect(xs_edges):
    """→ (每格類別, 每格頻段, 每句中位：類別陣列, 頻段陣列)"""
    C, F, SC, SF = [], [], [], []
    for x, e in xs_edges:
        c, f, seg = P.features(x, 48000, e); C.append(c); F.append(f)
        for (_, k), med in P.sentence_medians(c, f, seg).items():
            SC.append(k); SF.append(med)
    return np.concatenate(C), np.concatenate(F), np.array(SC), np.array(SF)


def table(C, F, mn=MIN):
    out, cnt = {q: np.full((len(P.CLASSES), len(P.BANDS)), np.nan) for q in QS}, []
    for k in range(len(P.CLASSES)):
        m = C == k; cnt.append(int(m.sum()))
        if m.sum() >= mn:
            for q in QS:
                out[q][k] = np.percentile(F[m], q, axis=0)
    return out, cnt


def opus(x):
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f64le", "-ar", "48000", "-ac", "1", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "33k", "-f", "ogg", "-"],
                         input=x.tobytes(), capture_output=True, check=True).stdout
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-f", "f64le", "-"], input=enc,
                                     capture_output=True, check=True).stdout, np.float64)
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


own = [mono(p) for p in sorted(glob.glob(f"{sys.argv[2]}/*.wav"))]
oc = collect([(x, pause_edges(x, 48000)) for x in own])
own_t, own_n = table(*oc[:2]); own_s, own_sn = table(*oc[2:], mn=20)
ms = [mono(p) for p in sorted(glob.glob(f"{sys.argv[3]}/*.wav"))]
e = np.cumsum([0] + [len(x) for x in ms])[:-1]; blk = np.concatenate(ms)
rc, pc = collect([(blk, e)]), collect([(opus(blk), e)])
(raw_t, raw_n), (op_t, _) = table(*rc[:2]), table(*pc[:2])
(raw_s, _), (op_s, _) = table(*rc[2:], mn=20), table(*pc[2:], mn=20)
off = {q: raw_t[q] - op_t[q] for q in QS}; soff = {q: raw_s[q] - op_s[q] for q in QS}
cap = {q: own_t[q] + off[q] for q in QS}; scap = {q: own_s[q] + soff[q] for q in QS}
L = lambda a: [[None if np.isnan(v) else round(float(v), 2) for v in row] for row in a]
json.dump(dict(source=f"本人 {sys.argv[2]}（{len(own)} 檔、{sum(len(x) for x in own) / 48000 / 60:.1f} 分鐘）；壓縮修正用 {len(ms)} 句模型",
               classes=P.CLASSES, bands=P.BANDS, own_frames=own_n, own_sentences=own_sn, pct={str(q): L(cap[q]) for q in QS},
               spct={str(q): L(scap[q]) for q in QS},
               own_pct={str(q): L(own_t[q]) for q in QS}, codec_offset={str(q): L(off[q]) for q in QS}),
          open(sys.argv[4], "w"), ensure_ascii=False, indent=1)
print("本人格數", dict(zip(P.CLASSES, own_n)), "每句中位數", dict(zip(P.CLASSES, own_sn)), "模型格數", dict(zip(P.CLASSES, raw_n)))
for k, c in enumerate(P.CLASSES):
    print(f"[{c} 每句中位] 模型 p95 超出本人 p95：", " ".join("—" if np.isnan(v) else f"{v:+.1f}" for v in raw_s[95][k] - scap[95][k]))
names = [f"{a}–{b}" for a, b in P.BANDS]
for k, c in enumerate(P.CLASSES):
    print(f"\n[{c}] 頻段 | 本人 p50/p95（扣壓縮後） | 模型 p50/p95 | 模型 p95 超出")
    for b, nm in enumerate(names):
        o50, o95, m50, m95 = cap[50][k, b], cap[95][k, b], raw_t[50][k, b], raw_t[95][k, b]
        flag = "" if np.isnan(o95) else f"{m95 - o95:+.1f}" + (" ←" if m95 - o95 > 1 else "")
        print(f"  {nm:>10} | {o50:6.1f} / {o95:6.1f} | {m50:6.1f} / {m95:6.1f} | {flag}")
