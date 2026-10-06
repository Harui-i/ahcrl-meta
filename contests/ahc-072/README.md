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

Modulaは層ごとのgeometryを使い、mass/sensitivityの配分や接続graphは計算しない。
共有embeddingは一度だけ分類する。既存checkpointのモデル重みは初期値として読み込めるが、
旧Modula optimizer stateの完全resumeには対応しない。
既存configのlrは全体更新RMSに合わせて換算済み。
算定方法と換算値は[lr移行記録](../../docs/modula_lr_migration.md)を参照。

## 1024手の学習と継続

履歴8手の1024手用設定は次を使う。PPOのエピソード上限と評価上限は1024手、
更新用の `rollout_steps` は512、gammaは0.99、GAE lambdaは0.95のまま。
過去の512手用設定と保存済みrunは変更しない。

- PPO: `configs/ppo_grid_attention_history_1024.toml`
- 教師あり学習: `configs/supervised_grid_attention_history_1024.toml`

教師あり学習は `--dataset` でPPO教師データを指定できる。教師データ生成は既に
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

## 相乗り挿入教師と教師あり学習

Rust教師は `eval/rulebase2.cpp` と同じ相乗り挿入アルゴリズムを使う。
空の操作列から始め、巣に近い個体から1匹ずつ追加する。既存ジャンプへの
相乗りは0手、新しいジャンプは1手として0-1 BFSで追加手数を最小化する。
塔が変わらない時間帯の区間圧縮、同色の連続部分の正規化、土台を使った
長距離ジャンプを扱う。時間制限による打ち切りやフォールバックは行わない。
完成した操作列を公式 `State::apply` で再生し、操作直前の盤面と正解actionを
エピソードごとに保存する。入力seedが同じなら生成結果も同じになる。
バイナリデータ形式（`A72TD001`）は従来どおり。
`--steps 5000000` を指定すると、500万サンプル以上になるまで完全なエピソードを
生成する（`--num-seeds` を併用した場合はseed数も上限になる）。総サンプル数と
seed情報は出力ファイルに `.json` を付けたメタデータに保存する。

```bash
cargo run --release --manifest-path contests/ahc-072/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- \
  --seed-start 1 --num-seeds 1000 \
  --output contests/ahc-072/artifacts/teacher/teacher_data.bin

uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_train.toml
```

模倣学習には盤面補助分類も既定で加わる。`terrain`・`height`・`top`・`bottom`・`color_count` を共有Encoderの特徴から予測し、各タスクの有効セル平均をタスク間で等重みに平均する。総損失は模倣損失 + 1.0 × 補助損失で、`[training] auxiliary_tasks` と `auxiliary_loss_weight` で変更できる。padding、塔がないセル、盤面にない色は対象から除外される。

合算検証損失が最小の方策は `artifacts/supervised/<run>/checkpoints/policy_best.pt`、
環境評価の平均スコアが最小の方策は `policy_best_score.pt` に保存される。
同点なら先のcheckpointを維持する。評価無効時はscore版を保存しない。
補助分類headは学習中にEncoderへ勾配を返すが、保存checkpointの `policy` 部分は従来の形式を保つため、PPO初期方策としてそのまま読み込める。
validation と同じタイミングで PPO と同じ固定 seed の環境評価を行い、`eval/score_*` を
W&B に記録する。評価結果と可視化用入出力は run の `evaluations.jsonl` と
`evaluations/step_<step>/` に保存される。[evaluation] セクションで seed 数や操作上限を変更できる。
既存PPOの初期方策に使う場合は、`model.channels` と `model.blocks` を揃えて実行する。

学習済みPPO方策の行動を模倣する場合は、チェックポイントで環境を実行して、各操作直前の盤面と選択 action を保存する。
データ形式は相乗り挿入教師と共通なので、生成後は既存の `train_supervised` を使える。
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

## 反転suffixと内積による条件付き行動head

`cell_stack_sequence_v7_suffix_dot` は、出発点を先に選ぶ自己回帰方策を維持し、
各kで飛ぶ部分を反転して共有の塔系列Encoderに通す。位置embeddingは
反転後の下端から0〜7に振り直し、空の段はmaskする。
出発点セル特徴・反転suffixのmean/max特徴・kをMLPに通し、
queryとsource biasを作る。着地点セル特徴の線形projectionをkeyとし、
`logit = query_k · key_destination / sqrt(channels) + source_bias_k` とする。
suffixは選択した出発点について最大8個だけEncodeし、着地点keyは盤面内で共有する。
条件付きlogit数は従来の144個のまま。

actor/criticの塔系列channelsを盤面channelsに揃える。actorは盤面表現と
反転suffixで色・段embeddingと系列CNNを共有し、optimizerでも一度だけ
計上する。上端/下端の直接参照は使わず、新actorのセルtokenからも
上端色とその巣への直接embeddingを除く。巣と色の関係は系列・盤面特徴から学習する。
既存v4〜v6の形状と設定は維持する。v7は既存方策checkpointと互換ではない。

BC設定 `configs/supervised_bc_suffix_dot_4096.toml` はjob 562の挿入教師と
B0の `run_20261005_235718/split.json` を使用し、64ch・CNN2・Attention2・履歴8、
BF16・実効batch1024（4回蓄積）・10,000更新で比較する。
PPO継続には `configs/ppo_bc_suffix_dot_4096.toml` と、同構成の
`--init-checkpoint <run>/checkpoints/policy_best_score.pt` を使う。
このPPO設定はcritic warmup 8更新を含む50M steps。

### 局所セル特徴とAttention文脈の融合

`cell_stack_sequence_v8_suffix_dot_local_fusion` はv7の内積head・source bias・
塔の幅・上端shortcut除去を維持し、Attentionと履歴処理後のセル特徴に
局所特徴を融合する。空間CNN後・token embedding前のセル特徴をlocal、
Attentionと履歴処理後をcontextとして、
`final_cell = Linear(concat(LayerNorm(local), LayerNorm(context)))` を使う。
aux・source head・着地点key・queryの出発点特徴は同じfinal_cellを参照する。
巣/global tokenと反転suffixの処理はv7のまま。

比較設定は `supervised_bc_suffix_dot_local_fusion_4096.toml`、PPO継続設定は
`ppo_bc_suffix_dot_local_fusion_4096.toml`。データ・split・学習条件はv7と揃え、
新規初期化で実行する。v7/v8はarchitectureを分けてcheckpointの取り違えを防ぐ。

### 系列の各色に巣への相対位置を渡す比較

`cell_stack_sequence_v9_suffix_goal_relative` はv8の系列入力に
`MLP((その色の巣座標 - 塔の出発点座標) / 20)` を加算する。
色・局所level embeddingと相対位置特徴を加算してから共有SequenceStackへ渡す。
盤面の全塔とkごとの反転飛翔系列で同じ相対位置MLPを使い、反転時は色と巣の位置の
対応を維持する。criticの盤面Encoderも同じ入力方式を使う。
上端色だけの直接参照は追加せず、内積head・source bias・局所融合はv8のまま。
候補移動量を使う位置スコアMLPはこの比較には追加しない。

BC設定は `supervised_bc_suffix_goal_relative_4096.toml`、PPO継続設定は
`ppo_bc_suffix_goal_relative_4096.toml`。BCはjob 570と同じrulebase2データ・split・
lr=0.005・aux5タスク・BF16・accumulation 4・10000更新で新規初期化から学習する。

### Modulaの配分廃止と既存比較設定

全Modula設定でmass/sensitivity配分を廃止した。geometry・初期化・勾配変換・momentumは
維持し、`modula_mass_allocation`と`modula_history_separate_allocation`は削除した。

`supervised_bc_suffix_dot_local_fusion_no_mass_4096.toml`と
`ppo_bc_suffix_dot_local_fusion_no_mass_4096.toml`は、配分なしで調整済みのlr=0.005を維持する。
ファイル名の`no_mass`は既存比較の識別用として残す。他の設定のlrはモデル構成ごとに
旧更新RMSへ合わせて換算し、全config/defaultのweight_decayを0にした。

`supervised_bc_b0_no_mass_4096.toml` はB0（v6・64ch・CNN2・Attention2・履歴8）を
job 570と同じrulebase2データ・split・lr=0.005・aux5タスク・BF16・accumulation 4・
10000更新で新規初期化から学習する比較設定。既存B0設定の換算lrは使わず、
v8との比較では学習条件を揃える。

Gumbelの新規開始時はconfigの`lr`または`--lr`を必ず指定する。
初期checkpointからlr・weight_decayは引き継がない。`gumbel_train.toml`には
現在の`ppo_modula.toml`相当のlr=0.00019193213を設定している。

## PPO教師によるBC比較とcritic warmup

job 550の500万行動データを使う比較設定は次の5組。BC/PPOとも履歴8手、
heads=4、評価seed 0〜99、温度1、上限4096手に揃えている。

| 構成 | channels | CNN blocks | Attention blocks | BC / PPO設定名 |
|---|---:|---:|---:|---|
| B0 | 64 | 2 | 2 | `supervised_bc_b0_4096.toml` / `ppo_bc_b0_4096.toml` |
| W1 | 96 | 2 | 2 | `supervised_bc_w1_4096.toml` / `ppo_bc_w1_4096.toml` |
| W2 | 128 | 2 | 2 | `supervised_bc_w2_4096.toml` / `ppo_bc_w2_4096.toml` |
| C1 | 64 | 4 | 2 | `supervised_bc_c1_4096.toml` / `ppo_bc_c1_4096.toml` |
| A1 | 64 | 2 | 4 | `supervised_bc_a1_4096.toml` / `ppo_bc_a1_4096.toml` |

BCはbatch=1024、最大10,000更新（epochs=5も上限）、1,000更新ごとに検証・環境評価する。
旧設定ではModula lr=0.5、aux5タスク・係数1.0を共通にしていた。
現在のlrは構成ごとに換算済み（[lr移行記録](../../docs/modula_lr_migration.md)）。

W1/W2/C1/A1は `gradient_accumulation_steps=4` により、実効batch=1024を
256例ずつ処理してから1回更新する。`batch_size` は実効batchであり、
step・評価間隔・最大更新数はoptimizer更新を数える。端数batchも全例を使用し、
模倣lossは例数、aux lossは各タスクの有効ラベル数で分割前と同じ重みにする。
検証も同じ分割数で処理する。

同4構成は `precision="bf16"` のautocastを使う。モデル重み・蓄積勾配・
optimizerのmaster weightsと更新・分類lossはFP32を維持し、環境評価も
BF16 autocastで実行する。既定値は `gradient_accumulation_steps=1`・
`precision="fp32"`。既存B0設定はこの既定値を維持する。
数値精度を揃えて比較したい場合はB0も `--gradient-accumulation-steps 4 --precision bf16`
で新しく実行する。BF16を使わずメモリだけ減らす場合は `--precision fp32` を指定する。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src uv run python3 \
  -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_bc_b0_4096.toml
```

`seed` はモデル初期化、`split_seed` は分割、`data_seed` はDataLoaderの順序とworkerの乱数を制御する。
分割は入力seed単位で行い、同じseedの複数episodeは同じ側に置く。
`exclude_eval_seeds=true`（既定値）は、評価有効時にそのseedの全episodeを
train/validation双方から除く。各runの `split.json` に分割、seed・行動数、
データのファイルサイズとepisode metadataのdigestを保存する。
この識別情報は全サンプル内容のchecksumではないため、生成済みデータは変更せずに使う。

初期化seedだけ変え、B0で保存した分割をそのまま再利用する例：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src uv run python3 \
  -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_bc_w1_4096.toml \
  --split-manifest contests/ahc-072/artifacts/supervised/<b0-run>/split.json \
  --seed 1
```

PPOには同じ構成のscore版checkpointを渡す。checkpointの読み込みは保存形式で判定し、
ファイル名には依存しない。既存のloss版・各評価時checkpoint・PPO checkpointも使える。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src uv run python3 \
  -m ahcrl.contests.ahc072.train_ppo \
  --config contests/ahc-072/configs/ppo_bc_b0_4096.toml \
  --init-checkpoint contests/ahc-072/artifacts/supervised/<b0-run>/checkpoints/policy_best_score.pt
```

BCから開始するときは新規criticをModula初期化し、保存済みactorをその後に読み込む。
`[training] critic_warmup_updates=8` の期間は固定actorでrolloutし、criticだけを
通常PPOと同じreturns・value loss・optimizerで学習する。512環境×512手なので
8 updatesは2,097,152 stepsで、終了目標50M stepsに含まれる。
warmup後はoptimizer・報酬正規化・環境・履歴を保って通常PPOへ移行する。
warmupの既定値は0。新規開始で正値を指定する場合はBC checkpointが必要。

ログの `phase=critic_warmup` / `phase=ppo`、W&Bの
`train/critic_warmup_active`・`train/critic_warmup_completed_updates` と
value loss・explained varianceで進行を確認できる。
通常周期に加えてwarmup終了時にもcheckpointを保存する。
途中からのresumeでは保存された完了warmup数を継承し、残りだけ実行する。

```bash
PYTHONPATH=src uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --resume-dir contests/ahc-072/artifacts/ppo/<bc-init-run> \
  --total-steps 50000000
```

BC/PPO共通の環境評価には `eval/unfinished_count`、`eval/completion_rate`、
`eval/remaining_mean`、`eval/completed_operations_mean` も記録する。
完了ケースがないときは `eval/completed_operations_mean` を省略する。
残存数は公式スコアと可視化出力の操作数から計算する。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。

AHC063 の実例では、公式toolsからのソース差分はこの bridge と `pub mod rl_bridge;` だけである。次で確認できる。

```bash
git diff --no-index contests/ahc-063/eval/ahc063/tools/src/lib.rs contests/ahc-063/tools/src/lib.rs
git diff --no-index /dev/null contests/ahc-063/tools/src/rl_bridge.rs
```

## Gumbel AlphaZero訓練

PPOのactor・criticとFP32 master weightsを引き継いで、探索による方策改善と
value学習へ移行する。Modulaのmomentumは新規にし、モデルの再初期化・再投影はしない。
モデル構成、gamma、操作上限、optimizerの設定と次の環境seedはPPOから継承する。
PPOの報酬scalerの標準偏差を固定し、探索・return・criticで同じ単位を使う。
塔attentionとgrid tower attentionのcheckpointに対応する。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_gumbel \
  --config contests/ahc-072/configs/gumbel_train.toml \
  --init-checkpoint contests/ahc-072/artifacts/ppo/run_20261005_012647/checkpoints/step_697303040.pt
```

1ラウンドは収集→学習。既定では64環境×128手を収集し、直近10ラウンドの
全データをシャッフルして1周学習する。途中エピソードは次ラウンドへ継続し、
収集区間末のvalueで割引returnをbootstrapする。終了したエピソードでは
bootstrapを0にする。`--total-rounds`はGumbel開始からの累積終了ラウンド数。
PPOのstep/updateは継承元情報として保存し、Gumbelのカウンタは0から数える。

探索は1手16 simulations、root候補8行動。Sequential Halvingの別root行動を
環境間でもまとめて展開し、通常は8→4→2→2のwaveでleafをバッチ推論する。
`--inference-batch-size`で盤面数、`--action-chunk-size`で合法行動評価の分割数を
調整できる。内部ノードも探索し、評価済みノードの結果を再利用する。
既定の推論batchは512盤面。CUDAではPPOと同じ`torch.compile`によるactor context・
criticの推論を使う。初回と新しいbatch shapeの初回はコンパイル時間がかかる。
短い計測でコンパイルを外す場合は`--no-compile-inference`を指定する。
探索のaction maskはRustからbit packingして送り、合法行動IDはCPUで列挙する。
GPUへは出発点合法性・高さのcompact maskと合法行動IDだけを転送する。

32収集stepごとに進捗と`infer`・`env`・`tree`の累積秒数を表示する。
`--collection-log-interval-steps 0`で途中表示を無効にできる。
JSONL・W&Bの`timing/search/`には推論全体、Rust展開＋通信、CPUの木探索、
入力準備、forwardのhost処理、出力転送待ち、node構築、推論batch数を記録する。
`--profile-search`を付けるとCUDA Eventによる`forward_gpu_seconds`も記録する。
`download_wait_seconds`には未完了GPU演算の待ちも含むため、純粋な転送時間ではない。
方策教師は合法行動全体の `softmax(log π + σ(completed Q))`で、
Gumbelノイズは行動選択のみに使う。既存の出発点と条件付き行動の確率を
掛け合わせ、合法な組だけを評価・保存する。

成果物は`artifacts/gumbel/<run>/`。20ラウンドごとと終了時にcheckpointを保存し、
`metrics.jsonl`に収集・学習時間、損失、探索数・深さ・leaf batch数を記録する。
PPOと同じ`episode/completed_count`と`episode/score_mean/min/max/std`も、
そのラウンド中に終了したエピソードだけを集計して標準出力・JSONL・W&Bへ記録する。
終了エピソードがないラウンドは件数0だけを記録し、score統計は省略する。
checkpointには直近10ラウンドのreplay全体も含むため、保存サイズはデータ量に比例する。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_gumbel \
  --resume-dir contests/ahc-072/artifacts/gumbel/<run> \
  --total-rounds 2000
```

再開は新しいrunへ分岐し、optimizer・FP32重み・replay・乱数・seed cursorを復元する。
途中の実環境と履歴は保存せず、新しいエピソードから収集を再開する。
再開時に変更できるのは終了ラウンド数、device、出力先、worker数、推論分割、
checkpoint間隔、推論compile・profile・進捗表示とW&Bの有効化・名前・mode。


### v10: 巣へのBFS距離

`cell_stack_sequence_v10_suffix_goal_bfs` はv9に、四近傍の床グラフでの巣への
最短距離を追加する。各スライムの系列入力にはその色の巣への距離、セル入力には
全12色の巣への距離をMLP経由で加える。距離は20で割り、到達可能フラグも渡す。
壁・未存在の巣・非連結セルは距離0と到達可能フラグ0で表す。
盤面系列と反転移動系列は同じ距離MLPを共有する。ActorとCriticの両方に適用する。

床と巣だけをキーにCPUのBFS結果をキャッシュするため、塔の変化では再計算しない。
GPUからの床・巣の転送は必要。PyTorch custom operatorとfake実装で
`torch.compile`のグラフ内からも利用できる。

BC設定は `supervised_bc_suffix_goal_bfs_4096.toml`、PPO継続設定は
`ppo_bc_suffix_goal_bfs_4096.toml`。BCのデータ・split・aux loss・BF16・4回accum・
学習率・評価条件はv9と同じ。

### v11–v14: 候補ごとのMLP補正

v10のdot積headとsource biasを維持し、選択したsourceの144候補に
候補MLPの補正logitを加える。入力は出発セル特徴、反転移動系列の表現、
k/8、Δrow/20、Δcol/20、および以下の候補特徴。

| architecture / config suffix | 追加する候補特徴 |
| --- | --- |
| `cell_stack_sequence_v11_candidate_motion` / `candidate_motion` | 移動量のみ |
| `cell_stack_sequence_v12_candidate_motion_nest` / `candidate_motion_nest` | 移動量＋全12色の出発点・行き先の巣フラグ |
| `cell_stack_sequence_v13_candidate_motion_distance` / `candidate_motion_distance` | 移動量＋全12色のBFS距離差 |
| `cell_stack_sequence_v14_candidate_motion_distance_nest` / `candidate_motion_distance_nest` | 上記の全部 |

距離差は(行き先−出発点)/20。未存在・到達不能の巣の距離差は0。
候補MLPはセル・系列をchannel幅へ投影したものと、39個の数値特徴をchannel幅へ
投影したものを加算し、GELU→Linear→GELU→Readoutで補正を出す。
数値入力は移動量3、距離差12、巣フラグ24で全構成共通。
使わない候補特徴の枠はゼロにするため、4構成のパラメータ数・初期値は同じ。
系列の投影はkごとに一度だけ行い、144候補へ展開する。
Criticはv10のまま。BC・PPO双方の通常推論・cached推論・joint logitsに対応する。

BC設定は `supervised_bc_<config suffix>_4096.toml`、PPO設定は
`ppo_bc_<config suffix>_4096.toml`。BCはv10と同じデータ・split・aux loss・
BF16・4回accum・学習率・seed 0–99評価で、各5000 optimizer steps。

### v15: 候補の帰巣匹数

`cell_stack_sequence_v15_candidate_motion_distance_returns` はv14の巣フラグを、
候補実行後の出発点・行き先それぞれで帰巣する匹数に置き換える。
出発点は残した系列の上端、行き先は移動集団の反転と既存の塔を含めて計算し、
巣と同色の上端連続部分を数える。整数で計算した0〜8匹を8で割ってNNへ渡す。
移動量・全12色のBFS距離差・dot積head・source biasは維持する。
39個の候補数値入力のうち旧巣フラグ24枠を帰巣数2枠＋ゼロ22枠に置き換えるため、
v11〜v14と候補MLPのパラメータ数・初期値は同じ。
BC・PPOの通常推論・cached推論・joint logitsで同じ計算を使う。

設定は `supervised_bc_candidate_motion_distance_returns_4096.toml` と
`ppo_bc_candidate_motion_distance_returns_4096.toml`。BCはv14と同条件で5000 optimizer steps。
