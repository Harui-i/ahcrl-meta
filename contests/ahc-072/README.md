# AHC072

- コンテスト: <https://atcoder.jp/contests/ahc072>
- 問題文: [problem_ja.md](problem_ja.md) / [problem_en.md](problem_en.md)
- 公式tools: `tools/`（原則編集しない）
- Rust RL環境: `rl-tools/`（`ahcrl-env-core` protocolを実装）
- 学習設定: `configs/`
- 成果物: `artifacts/`（git管理外）

## モデル構成

BC・PPO・Gumbel・教師データ収集は共通のv15モデルを使う。
`architecture`の既定値・唯一の対応値は
`cell_stack_sequence_v15_candidate_motion_distance_returns`。
それ以前の構成と専用の実験設定は削除した。保存済みv15の重みはそのまま読み込める。

塔の系列と反転移動系列は同じEncoderを共有し、channel幅もセルと揃える。
系列は色・高さ・巣への相対位置・その色の巣へのBFS距離を使い、mean/maxで集約する。
セルには全12色の巣へのBFS距離と到達可能性を追加する。
CNNの後、400セル・12巣・全体の413 tokenにAttentionをかけ、局所特徴と融合する。
標準学習設定は64 channels、CNN 2 blocks、Attention 2 blocks / 4 heads、行動履歴8手。

方策は出発点を選び、その出発点に条件付けて144候補を評価する。
移動系列を反転Encodeした表現と出発セルからqueryを作り、行き先keyとの内積に
source biasと候補MLPの補正を加える。候補MLPには次を渡す。

- 移動匹数k/8、行き先までのΔrow/20・Δcol/20。
- 全12色のBFS距離差（行き先−出発点）/20。未存在・到達不能は0。
- 候補実行後に出発点・行き先で帰巣する匹数/8。

帰巣匹数は、出発点の残した塔と、反転した移動集団を載せた行き先の塔について、
巣と同色の上端連続部分を数える。候補数値入力は39次元で、末尾22枠はゼロ。
既存v15 checkpointのparameter形状を維持するため、この予約領域を残す。
通常推論・cached推論・joint logitsで同じ候補計算を使う。

BFSは四近傍の床グラフ上で計算し、床・巣をキーにCPU側でキャッシュする。
塔の変化では再計算しない。GPUとの床・巣の転送は必要。
PyTorch custom operatorとfake実装により`torch.compile`でも利用できる。
CPU転送を含むBFS演算はCUDA graph captureの対象から外す。
PPOの推論・学習forwardはInductorでcompileし、CUDA graph capture/replayは無効にする。
rollout・warmupと学習graphを併用するとactor出力が非有限になり、
同じ入力でも学習graphなしでは正常になるケースを確認したため。
rolloutはactor contextと条件付きheadを個別にcompileし、samplingを外側で行う。
両headとsamplingをまとめてcompileするとbatch 512で非有限な確率が出るケースを確認したため。
`--resume-dir ... --compile`でcompileを再有効化できる。
BF16のmax集約をFP32で計算する理由は[備忘録](../../docs/torch_compile_max_pooling.md)を参照。
提出用TorchScriptのC++にも同じBFS演算を登録する。

## BCとPPO継続

```bash
uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_bc_candidate_motion_distance_returns_4096.toml

uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --config contests/ahc-072/configs/ppo_bc_candidate_motion_distance_returns_4096.toml \
  --init-checkpoint contests/ahc-072/artifacts/supervised/<run>/checkpoints/policy_best_score.pt
```

標準BC設定は5000 optimizer steps、BF16、batch 1024、4回gradient accumulation、
盤面補助loss付き。評価はseed 0–99、操作上限4096、温度1.0。
BCからPPOに移る際はarchitecture・channel・block・Attention・履歴の構成を揃える。
critic warmupはBC checkpointのpolicyを固定し、criticのみを学習する。

Modulaは層ごとのgeometryを使い、mass/sensitivityの配分や接続graphは計算しない。
共有embeddingは一度だけ分類する。旧Modula optimizer stateの完全resumeには対応しない。
学習率の換算は[lr移行記録](../../docs/modula_lr_migration.md)を参照。

PPOの`--resume-dir`はモデル、optimizer、FP32 master weights、PPO-EWMA、
報酬正規化、乱数状態、環境seedカーソル、累積step/updateを復元し、
新しいrun directoryとW&B runへ分岐する。元runには書き込まない。
途中盤面と履歴は保存しないため、新しいエピソードから開始する。
`--total-steps`は継承した累積stepを含む終了目標。モデル構成やrollout長は変更できない。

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
  --config contests/ahc-072/configs/supervised_bc_candidate_motion_distance_returns_4096.toml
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
`--max-operations 4096` で上書きでき、実際の上限はデータのJSON metadataにも保存する。
checkpointに上限がない場合は公式上限100000手を使う。
1例あたり約3.2KBのため、5M stepsのデータ本体は約16GBになる。

```bash
uv run python3 -m ahcrl.contests.ahc072.collect_policy_data \
  --checkpoint contests/ahc-072/artifacts/ppo/<run>/checkpoint_latest.pt \
  --steps 5000000 --max-operations 4096 \
  --num-envs 4096 --device cuda \
  --output contests/ahc-072/artifacts/teacher/ppo_teacher_5m.bin

uv run python3 -m ahcrl.contests.ahc072.train_supervised \
  --config contests/ahc-072/configs/supervised_bc_candidate_motion_distance_returns_4096.toml \
  --dataset contests/ahc-072/artifacts/teacher/ppo_teacher_5m.bin
```

```bash
uv run python3 -m ahcrl.contests.ahc072.train_ppo \
  --config contests/ahc-072/configs/ppo_bc_candidate_motion_distance_returns_4096.toml \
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

## Gumbel AlphaZero訓練

PPOのactor・criticとFP32 master weightsを引き継いで、探索による方策改善と
value学習へ移行する。Modulaのmomentumは新規にし、モデルの再初期化・再投影はしない。
モデル構成、gamma、操作上限、optimizerの設定と次の環境seedはPPOから継承する。
PPOの報酬scalerの標準偏差を固定し、探索・return・criticで同じ単位を使う。
v15のPPO checkpointに対応する。

```bash
uv run python3 -m ahcrl.contests.ahc072.train_gumbel \
  --config contests/ahc-072/configs/gumbel_train.toml \
  --init-checkpoint contests/ahc-072/artifacts/ppo/<run>/checkpoint_latest.pt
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
