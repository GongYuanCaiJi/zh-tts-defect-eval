# zh-tts-defect-eval

量中文 TTS 配音有沒有後製救不回來的毛病（破音粗糙、片內換聲線、念崩），用來比兩個版本誰比較少要重抽；附正式線的後製。

## 用法

1. 原廠和候選、每顆種子各打一次分，每個 wav 資料夾裡會寫出 `scores.json`：

   ```sh
   python ruler/score_all.py suite.json base_s3 --with-aac
   python ruler/score_all.py suite.json cand_s3 --base-dir base_s3 --with-aac
   ```

   破音、念崩、聲線一致性量的是原始 wav；`--with-aac` 另外量套上 `post/polish.py` 和 AAC 之後的音質和削波；候選要給 `--base-dir`，才會算和原廠同句二選一的分數。

2. 裁決：

   ```python
   import json, sys

   sys.path.insert(0, "ruler")
   import judge_opt

   load = lambda d: json.load(open(f"{d}/scores.json"))
   r = judge_opt.evaluate_multiseed_against_base(
       {s: load(f"cand_s{s}") for s in (3, 5, 7)},
       {s: load(f"base_s{s}") for s in (3, 5, 7)},
       null_noise={"metric_null_shift": 雜訊底},
       stage="stage2",
   )
   print(r["guard_pass"], r["guard_fails"])
   ```

   每軸各自判；至少兩顆種子變好、沒有一顆變差超過雜訊底；任何一軸缺值就判失敗。

3. 用之前先驗尺：
   - 雜訊底：原廠兩顆種子互比（`judge_opt.evaluate_against_base(load("base_s5"), load("base_s3"))`），`delta` 的絕對值。
   - `python ruler/canary_make.py <原廠 wav 資料夾> <輸出資料夾>` 做出的壞樣本要全部判失敗。
   - 門檻依你的聲音重定，例如 `score_all.py` 裡破音判斷的 115 Hz 是男聲。

## 目錄

| | |
|---|---|
| `ruler/` | 評測尺 `score_all.py`、裁決 `judge_opt.py`、造壞樣本 `canary_make.py`、尖銳度 `eval_studio_sharp.py`、VoxCPM2 編解碼器診斷 `audiovae_diag.py` |
| `post/` | 細修 `polish.py`、從你的錄音量範圍 `build_profile.py`、校準 `calibrate_polish.py`、響度 `loudness.py`；`voice_profile.json` 是作者的範圍，換成你的 |

## 環境

後製在本機跑：

```sh
uv sync && uv run --with pytest pytest -q post
uv run python post/build_profile.py post <你的錄音> <模型句子> post/voice_profile.json
```

`calibrate_polish.py` 的模型句子資料夾要有 `say.json`（`{檔名: 稿子}`），另外要一支吃 wav 吐 UTMOS 的 `score.py`。

尺照 Colab 的路徑寫，要準備：

| 路徑 | 放什麼 |
|---|---|
| `/content/VoxCPM/src` | VoxCPM 原始碼（`voxcpm==2.0.3`），`audiovae_diag.py` 用 |
| `/content/VoxCPM2_fp32` | 模型權重，`audiovae_diag.py` 用 |
| `/content/eval_assets/` | `urgent_mos/`（UrgentMOS）、`sig_bak_ovr.onnx`（DNSMOS） |
| `/content/eval-venv` | 另一個 venv，跑 UTMOS22 和 WavLM |

`suite.json` 格式：`{"suite": "dev", "items": [{"key": "a_0", "text": "這句稿子", "piece": "a"}]}`。wav 檔名是 `key`；同一支片的句子用同一個 `piece`，聲線一致性只在同一個 `piece` 裡比。
