"""響度（BS.1770，ffmpeg ebur128）。只用標準庫：剪輯和看板（系統 python）共用同一把尺。"""
import re
import subprocess


def lufs(path, ss=None, t=None):
    cut = ["-ss", str(ss), "-t", f"{t:.2f}"] if ss is not None else []
    o = subprocess.run(["ffmpeg", "-hide_banner", *cut, "-i", path, "-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    got = re.findall(r"I:\s+(-?[\d.]+) LUFS", o)
    return float(got[-1]) if got and float(got[-1]) > -60 else None   # 太短、近乎無聲：量不到就當沒有
