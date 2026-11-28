import unittest

import numpy as np

from .polish import BANDS, caps, polish

SR = 48000


def line(hiss_db):
    """前後各 0.3 秒靜音、中間 1.5 秒母音＋母音中間 0.2 秒高頻嘶聲（ㄙ），嘶聲比母音響 hiss_db（約）。
    母音＝120 Hz 諧波，各頻段的量照本人母音的中位（正常的母音，不該被動）。"""
    rng = np.random.default_rng(0)
    t = np.arange(int(1.5 * SR)) / SR
    hs = np.arange(1, 66) * 120
    amp = np.zeros(len(hs))
    for (lo, hi), d in zip(BANDS, caps(50, calibrated=False)[0]):
        k = (hs >= lo) & (hs < hi)
        amp[k] = np.sqrt(10 ** (d / 10) / k.sum())
    x = sum(a * np.sin(2 * np.pi * h * t) for a, h in zip(amp, hs)) * 0.1
    r = int(0.01 * SR)   # 真的母音不會從 0 瞬間跳到全音量：頭尾 10 ms 漸入漸出
    x[:r] *= np.linspace(0, 1, r); x[-r:] *= np.linspace(1, 0, r)
    a, b = int(0.65 * SR), int(0.85 * SR)
    spec = np.fft.rfft(rng.standard_normal(b - a))
    f = np.fft.rfftfreq(b - a, 1 / SR)
    noise = np.fft.irfft(spec * ((f > 4500) & (f < 7500)), b - a)
    x[a:b] = noise / np.sqrt((noise ** 2).mean()) * np.sqrt((x ** 2).mean()) * 10 ** (hiss_db / 20)
    pad = int(0.3 * SR)
    return np.concatenate([np.zeros(pad), x, np.zeros(pad)]), a + pad, b + pad


def band(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10((np.abs(np.fft.rfft(x)) ** 2)[(f >= lo) & (f < hi)].sum())


class Polish(unittest.TestCase):
    def test_loud_hiss_is_cut_vowel_untouched(self):
        x, a, b = line(6)
        x[0] = 0.1   # 第一個取樣（窗權重 0）也不能被動
        y = polish(x, SR)
        self.assertLess(band(y[a:b], 4500, 7500), band(x[a:b], 4500, 7500) - 3)
        np.testing.assert_allclose(y[:int(0.8 * SR)], x[:int(0.8 * SR)], atol=1e-6)

    def test_quiet_hiss_left_alone(self):
        x, _, _ = line(-20)
        np.testing.assert_allclose(polish(x, SR), x, atol=1e-6)

    def test_tick_in_silence_removed_speech_untouched(self):
        x, _, _ = line(-20)   # 前 0.3 秒是靜音
        x[:int(0.3 * SR)] = np.random.default_rng(1).standard_normal(int(0.3 * SR)) * 1e-4   # -80 dBFS 底噪
        k = int(0.15 * SR)
        x[k:k + 200] += 0.01 * np.hanning(200)   # 4 ms 小爆點
        y = polish(x, SR)
        self.assertLess(np.abs(y[k:k + 200]).max(), 0.002)
        np.testing.assert_allclose(y[int(0.4 * SR):int(0.8 * SR)], x[int(0.4 * SR):int(0.8 * SR)], atol=1e-6)

    def test_plosive_thump_before_vowel_cut(self):
        x, _, _ = line(-20)
        k, n = int(0.25 * SR), int(0.03 * SR)   # 母音前 50 ms：30 ms 的低頻「噗」
        f = np.fft.rfftfreq(n, 1 / SR)
        burst = np.fft.irfft(np.fft.rfft(np.random.default_rng(2).standard_normal(n)) * (f < 200), n)   # 沒音高的低頻氣流
        x[k:k + n] += burst / np.abs(burst).max() * 0.8 * np.hanning(n)   # 比母音響約 10 dB
        y = polish(x, SR)
        self.assertLess(band(y[k:k + n], 20, 150), band(x[k:k + n], 20, 150) - 6)
        np.testing.assert_allclose(y[int(0.5 * SR):int(0.8 * SR)], x[int(0.5 * SR):int(0.8 * SR)], atol=1e-6)

    def test_loud_burst_before_vowel_softened(self):
        x, _, _ = line(-20)
        k = int(0.29 * SR)   # 開口前 10 ms 一下很響的高頻尖峰
        x[k] += 0.035; x[k + 1] -= 0.035   # 尖峰超過上限約 8 dB、所在 10 ms 格仍算還沒開口
        hf = lambda v: band(v[k - 100:k + 100], 2000, 24000)
        y = polish(x, SR)
        self.assertLess(hf(y), hf(x) - 5)
        np.testing.assert_allclose(y[int(0.4 * SR):int(0.8 * SR)], x[int(0.4 * SR):int(0.8 * SR)], atol=1e-6)

    def test_empty_input(self):
        self.assertEqual(len(polish(np.zeros(0), SR)), 0)


if __name__ == "__main__":
    unittest.main()
