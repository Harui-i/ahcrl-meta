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

学習済みPPO方策の行動を模倣する場合は、チェックポイントで環境を実行して、各操作直前の盤面と選択 action を保存する。
データ形式は貪欲教師と共通なので、生成後は既存の `train_supervised` を使える。
既定の温度はcheckpointの `eval_temperature` を使い、温度0ならargmaxで行動する。
1例あたり約3.2KBのため、5M stepsのデータ本体は約16GBになる。

```bash
uv run python3 -m ahcrl.contests.ahc072.collect_policy_data \
  --checkpoint contests/ahc-072/artifacts/ppo/run_20260930_144226/checkpoint_latest.pt \
  --steps 5000000 \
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

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```

## Encoderの教師あり比較

模倣学習とは別に、盤面Encoderが情報を保持できるかを調べる。教師のactionを
予測する代わりに、保存済みの盤面から正解ラベルを生成する。ゲームスコアの評価は行わない。
通常の貪欲データを既定とし、データの再生成は不要。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_encoder_supervised \
  --config contests/ahc-072/configs/encoder_supervised.toml
```

予測するのは次の5種類。地形はスライムの有無と独立で、スライムのいる巣なし床も
「巣なし床」に含める。20×20へのpaddingは壁として評価せず、盤面サイズNで除外する。

| task | 分類 | 有効なマス |
|---|---|---|
| `terrain` | 壁、巣なし床、色0〜11の巣 | 盤面内すべて |
| `height` | 0〜8匹 | 床 |
| `top` / `bottom` | 最上段／最下段の色0〜11 | 塔がある床 |
| `color_count` | 色ごとの0〜8匹 | 床、盤面の色数Kまで |

設定例は `encoder_supervised.toml`（現行基準）、`encoder_sum_max.toml`、
`encoder_bottom.toml`（最下段を追加）、`encoder_no_direct.toml`（最上段・高さ・占有の
直接入力を除去）、`encoder_probe.toml`（凍結probe）。一つずつ起動して比較する。

`[model]`では `pooling = "mean" | "sum" | "max" | "mean+max" | "sum+max"`、
`top_passthrough`、`bottom_passthrough`、`height_input`、`occupied_input`、
`channels`、`blocks`（空間処理の深さ）、`sequence_blocks`（塔の系列処理の深さ）を指定する。
sumは固定定数8で割るため、meanとは異なり匹数による違いを保持する。
直接入力を除いた構成でも、系列の位置embeddingと盤面全体の色別匹数は使う。

`[training] feature_stage`は、一つのrunで一つだけ選ぶ。

- `tower`: 塔のpoolingと上下端の直接入力の直後。地形タスクは除外する。
- `cell`: マス特徴と盤面全体の特徴を融合した後。高さ・占有の直接入力はここで加わる。
- `spatial`: 空間処理後。既定値。壁の特徴は現行方策と同じくゼロになる。

この対象はCNNと塔attention方策が共用する盤面Encoderであり、塔attention本体や
sourceで条件付けるDecoderは含まない。

既定は線形headで、`--head mlp --head-hidden 64`で1隠れ層MLPに変更できる。
`--tasks height top bottom color_count`でタスクを選べる。
各タスクの有効要素で平均した交差エントロピーを等重みで平均する。
予測headはModulaグラフでも並列として宣言する。`ModuleDict`を直列と見なすと
登録順によって更新配分が変わるため、head順を逆転しても配分が同じことをテストする。
空の塔だけのbatchなど、そのタスクの有効要素がない場合はLossの平均から除外する。
最良checkpointは全検証データのタスク別平均Lossを平均した値で選ぶ。

### 凍結probe

模倣学習済みEncoderを固定して、予測headだけ学習する。
v1/v2のCNN・塔attention方策checkpointに対応し、Encoderの構成が一致しない場合はエラーにする。
幅と空間処理の深さを元の学習と揃える。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_encoder_supervised \
  --config contests/ahc-072/configs/encoder_probe.toml \
  --encoder-checkpoint contests/ahc-072/artifacts/supervised/<run>/checkpoints/policy_best.pt
```

元runの`config.json`と教師データから学習seedを復元し、probeの検証・テストseedとの
重複を拒否する。元の模倣学習の`seed`が0以外なら`--split-seed`も揃える。
元の`validation_fraction`と今回の`--holdout-fraction`も揃える。
元設定の場所が異なる場合は`--source-config /path/to/config.json`を指定する。
設定や元データがない場合は`--source-split /path/to/split.json`で、
元Encoderが学習した全入力seedを`{"train": [1, 2, ...]}`として明示する。
Encoderの直接学習runからも、`spatial`のcheckpointを使って凍結probeを起動できる。

### 分割・記録・比較

`split_seed`で入力seed単位に分割し、同じseedの全軌跡を同じ側に置く。
既定は学習90%、検証5%、テスト5%。既存模倣学習の90%/10%分割を再利用し、
残り10%を二分する。学習時の初期値・shuffle用の`seed`とは独立。
小さなfixtureでは各側に最低1seedを確保する。
テストは検証Lossで選んだcheckpointを最後に一度だけ評価する。

runは `artifacts/encoder_supervised/<run>/` に保存される。

- `config.json`、`dataset.json`、`split.json`: 設定、データ情報、各分割の入力seed。
- `metrics.jsonl`: 学習・検証の指標。学習指標はログ対象stepのbatch、検証は全検証データ。
- `validation_best.json`、`validation_latest.json`: クラス別件数、recall、混同行列を含む検証結果。
- `checkpoints/encoder_best.pt`: 検証Loss最小のEncoderとhead。
- `summary.json`: 最終テスト結果、パラメータ数、学習速度、推論速度、CUDAメモリ。
- `probe_source.json`: 凍結probeで確認した元の学習seedと出所。

accuracyだけでなく、出現クラスのmacro recall、高さ別成績、上下端色の高さ2以上での成績、
色別匹数の正数部分と色ごとの成績を記録する。未出現クラスのrecallは`null`（未評価）。
通常の貪欲軌跡では高い塔が少ないため、高さ0〜1での成績だけから高さ8の能力を判断しない。
必要なら`--dataset contests/ahc-072/artifacts/teacher/teacher_data_perturb15.bin`に変更する。
データfingerprintは全episodeのヘッダと最初・最後のsnapshotをhashしたもので、
ファイル全体のchecksumではない。

推論計測はdeviceに転送済みの固定batchで10回warmup後に100回実行する。
Encoder単体とhead込みを分け、CUDAでは同期して時間を測る。
学習samples/secはデータ読込・検証・ログ時間を除いた学習処理時間から計算する。
`[wandb] enabled = true`または`--wandb-enabled`でscalar指標をW&Bにも記録できる。

```bash
uv run python3 -m ahcrl.contests.ahc072.compare_encoder_runs \
  contests/ahc-072/artifacts/encoder_supervised/<run1> \
  contests/ahc-072/artifacts/encoder_supervised/<run2> \
  --output-dir contests/ahc-072/artifacts/encoder_comparison
```

`comparison.csv`と`comparison.md`を生成する。データ・分割・読み出し位置・head・学習条件・
計測環境が共通のrunに同じcohortを割り当て、その中でEncoder構成を比較する。
同じ構成を複数seedで学習した結果は平均・標本標準偏差・件数で集計する。
比較の際は`split_seed`を固定し、`seed`だけ変える。

### 最短帰巣ルートのEncoder診断

PPOでも `[model] context = "attention"` を指定すると、教師ありEncoderと同じ
CNN後の全床マスattentionをactor・criticそれぞれに追加できる。
`blocks = 2`、`attention_blocks = 2`、`attention_heads = 4`でCNN 2段＋attention 2段、
`context = "none"`、`blocks = 4`でCNN 4段になる。
このattentionは固定長のマス列を使うため `compile = true` に対応する。

既存5分類に `route_distance` と `route_first` を追加できる。
「現在の最上スライム1匹だけを動かし、他のスライムは動かさない」条件で、
帰巣までの最小操作数をRustのBFSで計算する。壁、踏み台、初手の塔の高さ、
着地前の高さ8制限を考慮する。巣上の出発点で起こる自動帰巣は、その出発点に
再訪しない最短経路の距離を変えない。全スライムを動かす全体最適手数ではない。

- `route_distance`: 塔のマスだけで0〜399操作を分類。400は到達不能。
  exact accuracy、到達可能サンプルのMAE（誤って到達不能を出した場合は400として計算）、
  距離別recall、高さ別精度を記録する。
- `route_first`: 最上1匹を動かす32候補（U/D/L/R × 飛距離1〜8）のうち、
  最短手数を達成する全初手を正解とする。
  Lossは `-log(sum(P(action) for action in optimal_actions))`。
  空マス、帰巣済み、到達不能は除外し、選択が正解集合に入る率と、方向だけの正解率を評価する。
  到達不能は距離タスクで学習する。教師が選んだ単一actionへの模倣ではない。

```bash
cargo build --release --manifest-path contests/ahc-072/rl-tools/Cargo.toml \
  --bin generate_route_labels
uv run python3 -m ahcrl.contests.ahc072.route_labels \
  --dataset contests/ahc-072/artifacts/teacher/teacher_data.bin \
  --output contests/ahc-072/artifacts/teacher/route_labels.bin \
  --samples-per-episode 64 --threads 8
uv run python3 -m ahcrl.contests.ahc072.train_encoder_supervised \
  --config contests/ahc-072/configs/encoder_routing.toml
```

各episodeから先頭・末尾を含む最大64盤面を均等抽出し、元データのindexと探索ラベルを
mmap可能なsidecarに保存する。既存タスクも同じ抽出盤面を使い、seed単位の90/5/5分割は維持する。
8 epochを上限に **4,000 optimizer step** で停止する。抽出データを複数周するため、
全盤面を使った従来の1 epoch比較とは別cohortとして扱う。

`encoder_routing_attention.toml` はCNNの後に全床マスの非因果attentionを2段追加する。
PPOのModula対応attentionブロックを再利用し、独立タスクheadは並列に質量分配する。
CNNだけの構成に比べてパラメータ数と計算量が増えるため、精度だけでなく速度も比較する。
これらはEncoderの直接教師あり学習であり、PPOの方策性能を検証する実験ではない。

### Encoder attention の optimizer / スケーリング比較

Encoder の `[model] attention_scaling` は `inverse_dim`（既定の `1/head_dim`）
または `inverse_sqrt_dim`（`1/sqrt(head_dim)`）を指定できる。
PPO の既定 attention は従来のまま。
`[training] initialization = "modula"` を指定すると AdamW も Modula と同じ
初期化を使える。既定の `"optimizer"` は optimizer ごとの従来の初期化。
最良 validation の `encoder_best.pt` に加え、最終 step の `encoder_final.pt` も保存する。

`artifacts/encoder_supervised/attention_entropy_*` の比較は、同じ seed・初期重み・
データ・4,000 step で Modula (`lr=0.3`) / AdamW (`lr=0.003`) と上記2種の
スケーリングを比較する。weight decay は両方0。スケーリングの効果を切り分けるため、
出力の `/3`、residual の分岐係数、Modula の質量・感度宣言は固定する。
この感度宣言の固定は実験上の選択で、変更した温度に対する理論的感度の検証ではない。
AdamW は既存 trainer の gradient clipping を使い、Modula は既存の幾何・射影を使う。

診断は同じ held-out 256盤面について、塔のあるマスを query とし、各層・各headの
`H(attention)/log(床マス数)`、最大確率、対応する色の巣への確率と一様分布比、
logit の標準偏差を測定する。一様分布なら正規化エントロピーと巣の一様分布比が1。
学習前・最終 step の結果を `attention_diagnostics.json` と W&B に保存する。
この比較の学習 seed は0のみで、optimizer ごとの LR 探索は行わない。
