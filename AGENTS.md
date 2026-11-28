# zh-tts-defect-eval — Agent Guide

- `ruler/`、`post/` 一改就會改到量法或成品；ruff 不檢查這兩個資料夾，改了要跑 `uv run --with pytest pytest -q`。
- CI: `.github/workflows/ci.yml` calls the shared workflow in `GongYuanCaiJi/.github`. Run `pre-commit run --all-files` before pushing.
- Baseline files come from `GongYuanCaiJi/repo-template`; change them there and run `copier update`, not by hand.
