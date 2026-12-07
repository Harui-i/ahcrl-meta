# AHC058

新しいAHCの作業ディレクトリ。

- コンテスト: https://atcoder.jp/contests/ahc058
- 問題文: [problem_ja.md](problem_ja.md) / [problem_en.md](problem_en.md)
- 公式tools: `tools/`（取得後は原則編集しない）
- Rust RL環境: `rl-tools/`（`ahcrl-env-core` protocolを実装する）
- PPO設定: `configs/`（`ahcrl.training` の名前空間付きTOML）
- Pahcer設定: `eval/pahcer_config.toml`
- PPO成果物: `artifacts/ppo/`（git管理外）

## PPO 学習

CPUで短い動作確認をする場合:

```bash
uv run python -m ahcrl.contests.ahc058.train_ppo --config contests/ahc-058/configs/ppo_smoke.toml
```

本学習は `ppo_train.toml` を指定する。PPO-EWMA と Modula optimizer が既定で有効で、W&B設定は `[wandb]` セクションで切り替える。チェックポイントは設定した artifact directory 配下に保存され、`--resume-dir` で再開できる。

## 最初にすること

1. `problem_ja.md` と `problem_en.md` に問題文を保存する。
2. `tools/` にAtCoder公式toolsを配置し、`cargo build --release --manifest-path tools/Cargo.toml`する。
3. [rl-tools/IMPLEMENTATION.md](rl-tools/IMPLEMENTATION.md) の順に、公式simulator・行動空間・観測・報酬を接続する。
4. `src/ahcrl/contests/ahc058/` のencoder・model・`train_ppo.py`を実装し、`ahcrl.envs.RustVecEnv` と `ahcrl.training` を利用する。
5. Rust環境の実装後に `make contest-check CONTEST=ahc-058` を通す。
6. `eval/main.cpp`を公式visで検証し、`make check`を通してからPPOを開始する。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```
