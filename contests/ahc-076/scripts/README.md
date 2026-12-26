# Scripts

`export_submit.py` は共通の `ahcrl.export`（Q4+TorchScript・プリフライト検査・パリティ検証）を使う。

```bash
# 学習前サイズ＆CPU速度チェック
uv run python scripts/export_submit.py --preflight --max-turns 100

# Export + C++ビルド + Rust↔C++パリティ確認
uv run python scripts/export_submit.py --compile --check-parity
```
