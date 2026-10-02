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

Modula graph は共有Encoderの後で source head と条件付き action head に
並列分岐する。Encoderも、地形・巣・塔の特徴を結合して cell encoder に通す枝と、
残数を global encoder に通す枝を並列にし、加算してから空間処理へ進む。
塔の色・高さembeddingは一度だけ質量を計上し、系列処理と上下端の直接参照へ分岐する。
塔attention方策では、Encoder後の既存マス特徴を残す経路とtoken処理経路も宣言する。

感度は既存の加算式で結合・分岐を保守的に扱う更新配分用の値であり、
pooling・正規化・観測の前処理まで含む厳密なLipschitz保証ではない。
共有する色・高さembeddingからの直接参照経路は、高さembeddingの寄与も含めた
保守的な宣言になる。graph修正により各層の更新配分は旧版から変わる。
既存checkpointを読み込む場合も、以後の更新には新しい配分を使う。

## 1024手の学習と継続

履歴8手の1024手用設定は次を使う。PPOのエピソード上限と評価上限は1024手、
更新用の `rollout_steps` は512、gammaは0.99、GAE lambdaは0.95のまま。
過去の512手用設定と保存済みrunは変更しない。

- PPO: `configs/ppo_grid_attention_history_1024.toml`
- 教師あり学習: `configs/supervised_grid_attention_history_1024.toml`

教師あり学習は `--dataset` でPPO教師データを指定できる。貪欲教師生成は既に
公式上限100000手まで扱うため、512手からの延長は不要。

`--resume-dir` はモデル、optimizer、FP32 master weights、PPO-EWMA、
報酬正規化、乱数状態、環境seedカーソル、累積step/updateを復元し、
毎回新しいrun directoryとW&B runへ分岐する。元runには書き込まない。
環境の途中盤面と行動履歴は保存していないため、新しいエピソードから開始する。
新runの `resume.json` に継承元checkpoint、開始step/update、設定変更を保存する。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --resume-dir contests/ahc-072/artifacts/ppo/<source-run> \
  --max-operations 1024 --eval-max-operations 1024 \
  --gamma 0.99 --total-steps 140324096 \
  --wandb-name ahc072-h8-1024-g099
```

`--total-steps` は追加step数ではなく、継承した累積stepを含む終了目標。
上の値は120324096 stepのcheckpointから20M step追加する例。
分岐時の `--config` は変更を許可した項目だけを含むTOMLにするか、
上のようにCLIで変更する。モデル構成や `rollout_steps` の変更は許可しない。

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

模倣学習には盤面補助分類も既定で加わる。`terrain`・`height`・`top`・`bottom`・`color_count` を共有Encoderの特徴から予測し、各タスクの有効セル平均をタスク間で等重みに平均する。総損失は模倣損失 + 1.0 × 補助損失で、`[training] auxiliary_tasks` と `auxiliary_loss_weight` で変更できる。padding、塔がないセル、盤面にない色は対象から除外される。

合算検証損失が最小の方策は `artifacts/supervised/<run>/checkpoints/policy_best.pt` に保存される。補助分類headは学習中にEncoderへ勾配を返すが、保存checkpointの `policy` 部分は従来の形式を保つため、PPO初期方策としてそのまま読み込める。
validation と同じタイミングで PPO と同じ固定 seed の環境評価を行い、`eval/score_*` を
W&B に記録する。評価結果と可視化用入出力は run の `evaluations.jsonl` と
`evaluations/step_<step>/` に保存される。[evaluation] セクションで seed 数や操作上限を変更できる。
既存PPOの初期方策に使う場合は、`model.channels` と `model.blocks` を揃えて実行する。

学習済みPPO方策の行動を模倣する場合は、チェックポイントで環境を実行して、各操作直前の盤面と選択 action を保存する。
データ形式は貪欲教師と共通なので、生成後は既存の `train_supervised` を使える。
既定の温度はcheckpointの `eval_temperature` を使い、温度0ならargmaxで行動する。
収集のエピソード上限はcheckpointの `max_operations` を使う。
`--max-operations 1024` で上書きでき、実際の上限はデータのJSON metadataにも保存する。
checkpointに上限がない場合は公式上限100000手を使う。
1例あたり約3.2KBのため、5M stepsのデータ本体は約16GBになる。

```bash
uv run python3 -m ahcrl.contests.ahc072.collect_policy_data \
  --checkpoint contests/ahc-072/artifacts/ppo/run_20260930_144226/checkpoint_latest.pt \
  --steps 5000000 --max-operations 1024 \
  --num-envs 4096 --device cuda \
  --output contests/ahc-072/artifacts/teacher/ppo_run_20260930_144226_5m.bin

uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_train.toml \
  --dataset contests/ahc-072/artifacts/teacher/ppo_run_20260930_144226_5m.bin
```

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

全マスをtoken化する比較構成は `supervised_grid_attention.toml` を使う。
塔情報を載せた400マスtokenに12個の巣tokenと全体tokenを加えた413個の固定長列へattentionをかける。
壁・paddingマスも床フラグと座標を持つtokenとして残すので、マス間の通路配置を直接扱える。
attention計算量は塔tokenだけの構成より大きい。PPOで使う場合は
`--model-architecture cell_stack_sequence_v6_grid_tower_attention` を指定する。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```
