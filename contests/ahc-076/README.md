# AHC076

短期AHC (4h) 向け作業ディレクトリ。

- コンテスト: https://atcoder.jp/contests/ahc076
- 問題文: [problem_ja.md](problem_ja.md) / [problem_en.md](problem_en.md)
- 公式tools: `tools/`（取得後は原則編集しない）
- Rust RL環境: `rl-tools/`（`ahcrl-env-core` protocolを実装する）
- PPO設定: `configs/`（`ppo_smoke.toml` / `ppo_fast.toml` / `ppo_train.toml`）
- 提出Export・検証: `scripts/export_submit.py`
- Pahcer設定: `eval/pahcer_config.toml`

## 4h 実行チェックリスト

1. 公式tools取得 & ビルド & seed 0..99生成:
   ```bash
   make contest-tools ahc076 TOOLS_URL="https://..."
   ```
2. `rl-tools/src/lib.rs` に公式 simulator・行動・観測・報酬を実装し、`make contest-fast CONTEST=ahc-076` を通す。
3. `src/ahcrl/contests/ahc076/encoder.py` と `model.py` の次元を合わせ、学習前にサイズとCPU速度を検査:
   ```bash
   uv run python contests/ahc-076/scripts/export_submit.py --preflight --max-turns 100
   ```
4. Smoke 学習で全パイプライン疎通を確認:
   ```bash
   uv run python -m ahcrl.contests.ahc076.train_ppo --config contests/ahc-076/configs/ppo_smoke.toml
   ```
5. `scripts/export_submit.py` 内の C++ `State`（入出力・遷移・観測）を実装し、Rust↔C++ パリティ確認:
   ```bash
   uv run python contests/ahc-076/scripts/export_submit.py --compile --check-parity
   ```
6. 本番学習 (`ppo_fast.toml` -> `ppo_train.toml`) を回しつつ、`cd contests/ahc-076/eval && pahcer run` で100ケース評価＆提出。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。
