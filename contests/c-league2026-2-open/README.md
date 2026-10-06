# C_LEAGUE2026_2_OPEN

新しいAHCの作業ディレクトリ。

- コンテスト: https://atcoder.jp/contests/c_league2026_2_open
- 問題文: [problem_ja.md](problem_ja.md) / [problem_en.md](problem_en.md)
- 公式tools: `tools/`（取得後は原則編集しない）
- Rust RL環境: `rl-tools/`（`ahcrl-env-core` protocolを実装する）
- PPO設定: `configs/`（`ahcrl.training` の名前空間付きTOML）
- Pahcer設定: `eval/pahcer_config.toml`
- PPO成果物: `artifacts/ppo/`（git管理外）

## 最初にすること

1. `problem_ja.md` と `problem_en.md` に問題文を保存する。
2. `tools/` にAtCoder公式toolsを配置し、`cargo build --release --manifest-path tools/Cargo.toml`する。
3. [rl-tools/IMPLEMENTATION.md](rl-tools/IMPLEMENTATION.md) の順に、公式simulator・行動空間・観測・報酬を接続する。
4. `src/ahcrl/contests/c_league2026_2_open/` のencoder・model・`train_ppo.py`を実装し、`ahcrl.envs.RustVecEnv` と `ahcrl.training` を利用する。
5. Rust環境の実装後に `make contest-check CONTEST=c-league2026-2-open` を通す。
6. `eval/main.cpp`を公式visで検証し、`make check`を通してからPPOを開始する。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```

## PPO-EWMA smoke training

`src/ahcrl/contests/c_league2026_2_open/` に、公式simulatorへ接続した
121-action（120個の投入操作＋終了）環境とModula対応Actor-Criticを実装している。smoke設定は
`lr = 0.0010254984`、`optimizer = "modula"`、`proximal_ewma = true` である。

```bash
PYTHONPATH=src uv run python3 -m ahcrl.contests.c_league2026_2_open.train_ppo \
  --config contests/c-league2026-2-open/configs/ppo_smoke.toml \
  --wandb-project ahcrl-meta-c-league2026-2 \
  --wandb-name c-league2026-2-smoke \
  --wandb-mode online
```

チェックポイントは `contests/c-league2026-2-open/artifacts/ppo/` に保存される。

## 教師データ生成と教師あり学習

Rust教師を公式generatorとsimulatorで実行し、各操作直前のtarget/occupiedと正解actionを
bit-packed datasetとして保存する。

```bash
cargo run --release --manifest-path contests/c-league2026-2-open/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- \
  --seed-start 0 --num-seeds 1000 \
  --output contests/c-league2026-2-open/artifacts/teacher/teacher_data.bin
```

教師あり学習の設定は
[`configs/supervised_train.toml`](configs/supervised_train.toml) にあり、runごとの
設定・ベストpolicy checkpointは `artifacts/supervised/` に保存される。
optimizerは `modula` / `adamw` を選択でき、デフォルトは`modula`・`lr = 0.0017157516`（教師あり学習用の換算値）。
Modulaのmass/sensitivity配分は廃止し、weight_decayの既定値は0。
[lr移行記録](../../docs/modula_lr_migration.md)に算定方法と換算一覧を記載している。
W&Bはoptimizer updateをstep軸にし、既定では100 updateごとにtrain指標、1,000 updateごとと
各epochの終わりにvalidation指標を記録する。間隔はTOMLの
`log_interval_steps` / `validation_interval_steps` で変更できる。

```bash
PYTHONPATH=src uv run python3 -m ahcrl.contests.c_league2026_2_open.train_supervised \
  --config contests/c-league2026-2-open/configs/supervised_train.toml
```

学習済みpolicyをPPOの初期値にする場合は、同じ `model.channels` / `model.blocks` を指定する。

```bash
PYTHONPATH=src uv run python3 -m ahcrl.contests.c_league2026_2_open.train_ppo \
  --config contests/c-league2026-2-open/configs/ppo_train.toml \
  --init-checkpoint contests/c-league2026-2-open/artifacts/supervised/<run>/checkpoints/policy_best.pt
```
