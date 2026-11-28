"""旁白細修（剪輯時對整段接好的旁白做一次）：一條通用規則，不再一類毛病寫一段。
每 10 ms 一格先分類（母音、齒音、換氣、其他子音；靜音不動），每類的每個頻段都有本人錄音量出來的範圍（voice_profile.json），
兩個時間尺度一起比：每一格比本人的每格範圍（一瞬間太響：噗、齒音尖峰），每一句的中位比本人的每句範圍（整句偏亮、整句子音偏重）。
超出的只壓超出的那一截（一格最多 MAX_CUT dB，馬上壓、RELEASE 秒放開），沒超出的一個取樣都不動。
每類 × 尺度 × 頻段組壓到本人哪個百分位（p95／只壓超過 p99 的極端／不壓）由自動校準決定、寫在 voice_profile.json 的 quantile：
一項一項量壓了自然度（UTMOS）掉多少，不傷的才留（post/calibrate_polish.py；換配音模型或本人參考錄音才重跑）。
量法：母音格＝頻段比整格（音色亮不亮）；其他格＝頻段比那句母音的中位（子音比母音響多少）。只看 8 kHz 以下（本人錄音只到 8 kHz），
8 kHz 以上跟著最高那段一起壓。範圍、分類和量法用同一個 features()，是同一把尺。
基準一句算一句（edges＝每句開頭的取樣位置），句與句的接點前後 SMOOTH 秒漸變，整段一起處理，接點不會各修各的而跳。
另外兩種是一瞬間的，不是頻段的事：安靜處孤立小爆點（deticks）、開口前送氣「噴」（deburst）。
範圍表用 post/build_profile.py 從自己的錄音量出來。
"""

import json
import os

import numpy as np

MAX_CUT = 12.0    # 一格一個頻段最多壓幾 dB
RELEASE = 0.03    # 放開時間（秒）：壓完慢慢回來，避免一格一格跳
BURST_CAP = -15.0  # 開口前送氣「噴」的尖峰比那句 p95 最多響幾 dB（本人 p95 −15.2）
FRAME_BATCH = 1500   # 一批 15 秒，壓低切窗和 FFT 的尖峰記憶體
SMOOTH = 0.05     # 句與句接點前後幾秒漸變
Q = 95            # 範圍取本人第幾百分位
ITER = 6          # 數字上反覆算幾次
ROUNDS = 3        # 拿處理後的聲音重量、補壓幾輪
SENT_MIN = 5      # 一句某類至少幾格才算那句的中位
BANDS = ((20, 150), (150, 300), (300, 600), (600, 1200), (1200, 2000), (2000, 3000), (3000, 4000), (4000, 5500), (5500, 8000))
CLASSES = ("voiced", "sib", "breath", "other")
PROFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_profile.json")


def _db(v):
    return 10 * np.log10(np.maximum(v, 1e-12))


def _per_seg(v, mask, seg, stat=np.median):
    """每格換成「所在那句、mask 為真的格」的 stat；那句不到 10 格就用整段的（整段也不到就 nan）。"""
    out = np.full(len(v), stat(v[mask]) if mask.sum() >= 10 else np.nan)
    for k in np.unique(seg):
        m = seg == k
        if (m & mask).sum() >= 10:
            out[m] = stat(v[m & mask])
    return out


def _p95(v):
    return np.percentile(v, 95)


def _seg(n, hop, edges):
    """每格（第 i 格從 i*hop 取樣開始）屬於第幾句；edges＝每句開頭的取樣位置（含 0），沒給就整段一句。"""
    return np.zeros(n, int) if edges is None else np.searchsorted(np.asarray(edges)[1:], np.arange(n) * hop + hop // 2, side="right")


def _ramp(v):
    """句與句接點前後 SMOOTH 秒漸變（一句之內是常數，平均完不變）。"""
    k = int(SMOOTH * 100)
    return np.convolve(np.pad(v, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") if k and len(v) > 2 * k else v


def features(x, sr, edges=None):
    """每格（32 ms 窗、10 ms 一格，第 i 格從 i*10 ms 開始，整段每 10 ms 都有一格）→ (類別：0–3 照 CLASSES、−1 靜音, 每格每頻段的相對 dB, 第幾句)。"""
    cls, B, seg = _bands(x, sr, edges)
    return cls, relative(cls, B, seg), seg


def _frame_stats(x, sr, classify):
    """每格的頻段能量，只有第一次分類需要前 3 欄的總能量、高頻能量和音高明顯程度。"""
    N, H = int(0.032 * sr), int(0.01 * sr)
    n = -(-len(x) // H)
    xp = np.concatenate([x, np.zeros(N)])
    f = np.fft.rfftfreq(N, 1 / sr)
    if classify:
        stop = np.fft.rfftfreq(2 * N, 1 / sr) >= 8000
    starts, cols = np.arange(n) * H, []
    win = np.hanning(N)
    for c in range(0, n, FRAME_BATCH):
        fr = xp[starts[c:c + FRAME_BATCH, None] + np.arange(N)]
        spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
        bands = [spec[:, (f >= a) & (f < b)].sum(1) for a, b in BANDS]
        if classify:
            z = np.fft.rfft(fr - fr.mean(1, keepdims=True), 2 * N)
            z[:, stop] = 0   # 音高的自相關也先濾掉 8 kHz 以上
            ac = np.fft.irfft(np.abs(z) ** 2)[:, :N]
            clar = ac[:, sr // 400: sr // 80].max(1) / np.maximum(ac[:, 0], 1e-12)
            bands[:0] = [spec[:, f < 8000].sum(1), spec[:, (f >= 4000) & (f < 8000)].sum(1), clar]
        cols.append(np.column_stack(bands))
    return np.concatenate(cols)


def _bands(x, sr, edges):
    """→ (類別, 每格每頻段的絕對 dB, 第幾句)。"""
    N, H = int(0.032 * sr), int(0.01 * sr)
    n = -(-len(x) // H)
    if len(x) < N:
        return np.full(n, -1), np.zeros((n, len(BANDS))), np.zeros(n, int)
    stats = _frame_stats(x, sr, classify=True)
    total, hf, clar = stats[:, :3].T
    lvl, seg, allf = _db(total), _seg(n, H, edges), np.ones(n, bool)
    loud = lvl > np.maximum(_per_seg(lvl, allf, seg, _p95) - 40, _per_seg(lvl, allf, seg, lambda v: np.percentile(v, 10)) + 10)
    voiced = loud & (clar > 0.5)
    sib = loud & ~voiced & (hf / np.maximum(total, 1e-12) > 0.5)
    breath = loud & ~voiced & ~sib & (lvl < _per_seg(lvl, loud, seg) - 12)
    cls = np.full(n, -1)
    for k, m in enumerate((voiced, sib, breath, loud & ~voiced & ~sib & ~breath)):
        cls[m] = k
    if voiced.sum() < 10:
        cls[:] = -1
    return cls, _db(stats[:, 3:]), seg


def relative(cls, B, seg):
    """絕對 dB → 相對：母音格＝頻段比整格；其他格＝頻段比那句母音整格的中位（接點前後漸變）。"""
    tot = _db((10 ** (B / 10)).sum(1))
    if (cls == 0).sum() < 10:
        return np.full(B.shape, np.nan)
    vmed = _ramp(_per_seg(tot, cls == 0, seg))
    return np.where((cls == 0)[:, None], B - tot[:, None], B - vmed[:, None])


def sentence_medians(cls, feat, seg):
    """每句每類（那句那類至少 SENT_MIN 格）各頻段的中位 → {(句, 類): 陣列}。"""
    out = {}
    for s in np.unique(seg):
        for k in range(len(CLASSES)):
            m = (seg == s) & (cls == k)
            if m.sum() >= SENT_MIN:
                out[s, k] = np.median(feat[m], 0)
    return out


def caps(q=Q, key="pct", calibrated=True):
    """(類別 × 頻段) 的上限 dB；key＝pct 每格、spct 每句中位。本人錄音那格太少就 nan＝不壓。
    calibrated：照校準給每格的百分位（95＝壓到本人 p95、99＝只壓超過 p99 的極端、null＝不壓），q 不用；沒校準過就全用 q。"""
    with open(PROFILE) as f:
        p = json.load(f)
    tab = lambda q: np.array([[np.nan if v is None else v for v in row] for row in p[key][str(q)]], float)
    lv = p.get("quantile", {}).get(key)
    if lv is None or not calibrated:
        return tab(q)
    lv = np.array([[np.nan if v is None else v for v in row] for row in lv], float)
    c = np.full(lv.shape, np.nan)
    for v in np.unique(lv[~np.isnan(lv)]):
        c[lv == v] = tab(int(v))[lv == v]
    return c


def deticks(x, sr):
    """安靜處的孤立小爆點壓回前後安靜處的音量（2 ms 一格量；只動那幾毫秒）。"""
    h = int(0.002 * sr); n = len(x) // h
    if n < 21:
        return x
    db = 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-12)
    y, k = x.copy(), 10
    while k < n - 10:
        if db[k] > -62:
            e = k
            while e < n and db[e] > -62:
                e += 1
            around = np.r_[db[k - 10:k], db[e:e + 10]]
            if e - k <= 6 and around.max() < -62 and db[k:e].max() > db[k - 10:k].mean() + 15:
                a, b = k * h, e * h
                g = 10 ** ((around.mean() - db[k:e].max()) / 20)
                ramp = np.minimum(1, np.minimum(np.arange(b - a + 2 * h) + 1, np.arange(b - a + 2 * h)[::-1] + 1) / h)   # 前後 2 ms 漸入漸出
                lo, hi = max(0, a - h), min(len(y), b + h)
                y[lo:hi] *= 1 - (1 - g) * ramp[:hi - lo]
            k = e
        k += 1
    return y


def deburst(x, sr, edges=None):
    """開口前那一下送氣「噴」（ㄊㄎㄑㄔ 的爆破，能量在 2–6 kHz）太響的，2 kHz 以上壓到剛好 BURST_CAP（尖峰前後 2 ms 整段壓、外面 1 ms 漸變）。
    噴＝2 kHz 以上的訊號單點超過前後 5 ms 平均 10 倍、1 ms 後就退回、所在 10 ms 格還沒開口（比那句 p95 低 30 dB 以上）、30 ms 內開口。
    響度＝那一點比那句 10 ms 格 p95 高幾 dB；BURST_CAP 取本人關降噪錄音同樣的噴的 p95（−15.2 dB），模型 p95 −13.3、每分鐘多 4 倍。"""
    H = sr // 100; n = len(x) // H
    if n < 10:
        return x
    lvl = 10 * np.log10((x[:n * H].reshape(n, H) ** 2).mean(1) + 1e-20)
    p95 = _per_seg(lvl, np.ones(n, bool), _seg(n, H, edges), _p95); speech = lvl > p95 - 30
    hp, L, m = np.zeros(len(x)), 6000 * H, sr // 10   # 2 kHz 以上，一批 60 秒、前後多算 0.1 秒再丟掉
    for a in range(0, len(x), L):
        lo, hi = max(0, a - m), min(len(x), a + L + m)
        hp[a:min(a + L, len(x))] = np.fft.irfft(np.fft.rfft(x[lo:hi]) * (np.fft.rfftfreq(hi - lo, 1 / sr) > 2000), hi - lo)[a - lo:a - lo + min(L, len(x) - a)]
    a = np.abs(hp); w = sr // 200; ms = sr // 1000
    med = np.convolve(a, np.ones(w) / w, "same") + 1e-9
    y, last = x.copy(), -sr
    for i in np.where(a > 10 * med)[0]:
        fi = i // H
        if i - last < sr // 50 or fi >= n or speech[fi] or not speech[fi + 1:fi + 4].any() or i + ms + w >= len(x):
            continue
        if np.abs(hp[i + ms:i + ms + w]).mean() >= 2 * med[i]:
            continue
        last = i
        over = 20 * np.log10(a[max(0, i - ms):i + ms].max()) - p95[fi] - BURST_CAP
        if over > 0:
            lo, hi = max(0, i - 3 * ms), min(len(x), i + 3 * ms)
            ramp = np.clip(np.minimum(np.arange(hi - lo), np.arange(hi - lo)[::-1]) / ms, 0, 1)   # 中間 4 ms 整段壓、前後 1 ms 漸變
            y[lo:hi] -= (1 - 10 ** (-over / 20)) * ramp * hp[lo:hi]
    return y


def _excess(cls, B, seg, c, sc):
    """每格每頻段超出範圍幾 dB（沒超出 ≤ 0）：每格比每格範圍、每句那類的中位比每句範圍，取大的。
    整句的量只在母音接點前後漸變（母音音色要接得順；換氣、子音常在句頭句尾，漸變會把該壓的平均掉）。"""
    feat = relative(cls, B, seg)
    exc = np.full(B.shape, -np.inf)
    m = cls >= 0
    exc[m] = np.nan_to_num(feat[m] - c[cls[m]], nan=-np.inf)   # 沒有每格上限的格：不讓 nan 把整句那層也吃掉
    for (s, k), med in sentence_medians(cls, feat, seg).items():
        e = np.nan_to_num(med - sc[k], nan=-np.inf)
        if (e > 0).any():
            tr = np.zeros(B.shape); tr[seg == s] = np.maximum(e, 0)
            if k == 0:
                tr = np.column_stack([_ramp(tr[:, b]) for b in range(tr.shape[1])])
            km = cls == k
            exc[km] = np.maximum(exc[km], tr[km])
    return np.nan_to_num(exc, nan=0.0, neginf=0.0)


def _apply(x, sr, cut):
    """每格每頻段壓 cut dB（整段照那段的量、邊界一格漸變；32 ms 窗、10 ms 一格）。"""
    N, H = int(0.032 * sr), int(0.01 * sr)
    f = np.fft.rfftfreq(N, 1 / sr)
    W = np.eye(len(BANDS))[np.clip(np.searchsorted([hi for _, hi in BANDS], f, side="right"), 0, len(BANDS) - 1)]
    W = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], "valid"), 0, W)
    win = np.sqrt(np.hanning(N + 1)[:N])
    pad = np.concatenate([x, np.zeros(N)])
    y, norm = np.zeros(len(pad)), np.zeros(len(pad))
    for i, s in enumerate(range(0, len(x), H)):
        seg = pad[s:s + N] * win
        g = 10 ** (-(W @ cut[i]) / 20) if cut[i].any() else 1.0
        y[s:s + N] += np.fft.irfft(np.fft.rfft(seg) * g, N) * win
        norm[s:s + N] += win ** 2
    return np.where(norm[:len(x)] > 1e-6, y[:len(x)] / np.maximum(norm[:len(x)], 1e-9), x)   # 窗權重是 0 的取樣（第一個）照原樣


def _smooth(cut):
    a = np.exp(-0.01 / RELEASE)          # 每格 10 ms：馬上壓、慢慢放
    out = cut.copy()
    for i in range(1, len(out)):
        out[i] = np.maximum(out[i], out[i - 1] * a)
    out[out < 0.01] = 0.0                # 放到 0.01 dB 以下就算放完，後面的聲音一個取樣都不動
    return out


def polish(x, sr, edges=None, q=Q):
    """一段單聲道 → 細修後（長度不變；沒有超出範圍的就原樣回）。edges：整段接好的旁白裡每句開頭的取樣位置（含 0），沒給就當一句。
    閉環：壓完拿處理後的聲音重新量（類別沿用原本的），還超出的再補壓，最多 ROUNDS 輪。"""
    if len(x) == 0:
        return x
    x = deburst(deticks(x, sr), sr, edges)
    cls, B, seg = _bands(x, sr, edges)
    c, sc = caps(q), caps(q, "spct")
    cut = np.zeros(B.shape)
    for _ in range(ITER):   # 先在數字上算：壓了一段，整格和母音基準也會變小、其他段的相對值會升
        exc = _excess(cls, B - cut, seg, c, sc)
        if exc.max() < 0.1:
            break
        cut = np.clip(cut + np.maximum(exc, 0), 0, MAX_CUT)
    if not cut.any():
        return x
    y = _apply(x, sr, _smooth(cut))
    for _ in range(ROUNDS):   # 只重量每段能量；母音、子音等沿用原本分類
        exc = _excess(cls, _db(_frame_stats(y, sr, classify=False)), seg, c, sc)
        if exc.max() < 0.3:
            break
        cut = np.clip(cut + np.maximum(exc, 0), 0, MAX_CUT)
        y = _apply(x, sr, _smooth(cut))
    return y
