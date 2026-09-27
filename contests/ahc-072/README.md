# AHC072

新しいAHCの作業ディレクトリ。

- コンテスト: <https://atcoder.jp/contests/ahc072>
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
4. `src/ahcrl/contests/ahc072/` のencoder・model・`train_ppo.py`を実装し、`ahcrl.envs.RustVecEnv` と `ahcrl.training` を利用する。
5. Rust環境の実装後に `make contest-check CONTEST=ahc-072` を通す。
6. `eval/main.cpp`を公式visで検証し、`make check`を通してからPPOを開始する。

## PPO訓練

`uv run python -m ahcrl.contests.ahc072.train_ppo --config contests/ahc-072/configs/ppo_modula.toml`
で学習する。既定 optimizer は Modula、PPO-EWMA は有効（center of mass 256）。
標準設定は W&B に学習・評価スコア、損失、速度、タイミングを記録する。
宙返りジャンプの上限は `[training] max_operations` で指定でき、既定値は
問題文どおり 100000 回。検証時の上限は `[evaluation] max_operations` で指定できる。
方策は合法な出発点を先に選ぶ。その位置と相対座標で条件付けたCNNから、
移動先マスごとに残す匹数のスコアを出し、合法な組を選ぶ。

## 貪欲教師と教師あり学習

Rust教師は塔の一番上のスライムをランダムに選び、その1匹だけを合法ジャンプで
巣へ運ぶ最短経路をBFSで探す。到達できない個体は飛ばし、操作直前の盤面と
正解actionをエピソードごとに保存する。乱数は入力seedで固定される。

```bash
cargo run --release --manifest-path contests/ahc-072/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- \
  --seed-start 1 --num-seeds 1000 \
  --output contests/ahc-072/artifacts/teacher/teacher_data.bin

uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_train.toml
```

検証損失が最小の方策は `artifacts/supervised/<run>/checkpoints/policy_best.pt` に保存される。
validation と同じタイミングで PPO と同じ固定 seed の環境評価を行い、`eval/score_*` を
W&B に記録する。評価結果と可視化用入出力は run の `evaluations.jsonl` と
`evaluations/step_<step>/` に保存される。[evaluation] セクションで seed 数や操作上限を変更できる。
既存PPOの初期方策に使う場合は、`model.channels` と `model.blocks` を揃えて実行する。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --config contests/ahc-072/configs/ppo_modula.toml \
  --init-checkpoint contests/ahc-072/artifacts/supervised/<run>/checkpoints/policy_best.pt
```

塔と巣の token に非因果 attention をかける方策は、別設定で教師あり学習できる。
教師データと `source → 条件付き行動` の損失は CNN と共通で、
`architecture`・`channels`・`blocks`・`attention_blocks`・`attention_heads` を
PPO 側と揃えてチェックポイントを読み込む。可変長 token を使うため PPO の
`compile` は `false` にする。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_transformer.toml

uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --config contests/ahc-072/configs/ppo_transformer.toml \
  --init-checkpoint contests/ahc-072/artifacts/supervised/<run>/checkpoints/policy_best.pt
```

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```
