# AHC074: 固定紙の教師と模倣学習

紙の設計には既存環境と同じ `frequent_four` を使う。連続する4窓ごとに、
入力の商品一覧で頻出する上位4パターンの紙を用意し（計64枚）、各窓の白・黒の
単独紙を加える（計128枚）。設計後は変更せず、紙の並べ替えだけを学習する。
`basic`（追加64枚を穴にする設計）も教師・環境の双方で指定できる。

## 教師の考え方

`rl-tools/src/teacher.rs` が共有のルールベース教師。
どの紙も4窓のグループをまたがないため、16グループを独立に処理できる。
各グループの現在の並びから、目標と一部でも色が異なる紙を選び、グループの
最も奥へ移す操作だけを探索する。目標と完全に一致する紙は動かさない。
各窓の正しい単独紙が必ず残るので、必ず目標表示へ到達する。

1グループの不一致紙は最大8枚（4枚のブロック紙＋4枚の逆色の単独紙）。
移動済みの部分集合を状態とする幅優先探索は最大256状態で終了する。
その時点で見えている紙だけを動かし、この操作方針の範囲で最短の操作列を選ぶ。
すべての挿入・並べ替えを含む大域的な最短解ではない。
1注文で各不一致紙を高々1回動かすので、最大128操作となり制約384操作を満たす。
紙を挿す深さは「そのグループの最奥と等価な最も浅い位置」を選ぶ。
将来の注文は使わず、注文間では実際の並びを引き継ぐ。

`rl-tools/src/bin/teacher.rs` は対話実行用のRustプログラム。
全注文を先読みせず、設計と各回答をflushし、`-1` なら終了する。

```bash
cargo build --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml --bins
cargo build --release --manifest-path contests/ahc-074/tools/Cargo.toml --bin tester
contests/ahc-074/tools/target/release/tester \
  contests/ahc-074/rl-tools/target/release/teacher \
  < contests/ahc-074/tools/in/0000.txt > /tmp/ahc074-teacher.out
```

`teacher` の第1引数で `basic` / `frequent_four` を指定できる。
AtCoderへの単一ファイル提出用に自己完結させたファイルではなく、ローカルの
Cargoプロジェクトとしてビルドする。推論にPythonや学習モデルは使わない。

## 教師データ生成

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- \
  --seed-start 0 --num-seeds 100 --paper-design frequent_four \
  --output contests/ahc-074/artifacts/teacher.bin
```

公式generatorで入力を作り、既存RL環境の `step` を通して教師を実行する。
環境と同じ自動Finishを使い、操作前の観測とactionを保存する。
各エピソードを公式parser/scorerでも検証し、誤注文や採点の不一致があれば失敗する。
完了まで `.partial` に書き込み、成功時に出力名へrenameする。
末尾の `.json` にはseed範囲・操作数・seedごとの教師スコアを記録する。

`A74TD001` のバイナリ形式はlittle endian。
紙は各エピソードに1回だけ保存し、各サンプルでは並び・目標・global特徴・actionだけを
保存する。Python側はmmapで読むので、全観測をRAMへ展開しない。
1サンプル276 bytesで、100seedは概ね520万サンプル・1.45 GB。

- 全体header: magic 8 bytes、episode数 u64、design ID u8（basic=0、frequent_four=1）。
- episode header: seed u64、sample数 u32、plates U8[192,64]。
- sample: positions U8[192]、target U8[64]、global F32[4]、action u32。
- 読み込み時に紙・並び・目標をNNUE用のU8観測へ変換し、actionを2305行動へ写像する。
  保存形式は変更していないので、既存の教師データを再生成する必要はない。

## 学習とアーキテクチャ比較

```bash
uv run python3 -m ahcrl.contests.ahc074.train_supervised \
  --config contests/ahc-074/configs/supervised_train.toml
```

PPOと同じNNUE `PPOModel.policy` に対して、2305行動のjoint logitsと教師actionの
交差エントロピー（batch平均NLL）を最小化する。違法行動はmaskする。
criticは学習しない。特徴構成と差分推論は[README](README.md#モデル)を参照。
既定optimizerはModula。`--optimizer adamw` でも比較できる。
すべてFP32で、`torch.compile` の有無は `--compile` / `--no-compile` で選べる。
W&Bを使う場合は `--wandb-enabled` を加える。既定ではローカルに記録する。

train/validationは入力seed単位で分割し、評価用seedは両方から除く。
`split.json` に分割・データのSHA256を記録する。再開時も同じデータと分割を確認する。
1 epochはデータ全体の1巡ではなく、`steps_per_epoch × batch_size` 個の復元抽出。
validationも固定seedの復元抽出で同じサンプルを毎回比較する。

W&Bの横軸は累積optimizer更新数 `train/optimizer_steps`。
学習指標は既定50更新ごと（`log_interval_steps`）に、その区間の平均を記録する。
`--log-interval-steps 1` なら毎更新記録する。再開後も更新数を引き継ぐ。
`global_step` は消費した学習サンプル数で、optimizer更新数とは異なる。

既定は20 epoch × 1,000更新 = 20,000更新、batch size 256なので
計5,120,000サンプルを抽出する。データ全体を20周する意味ではない。
validationは各epoch末に最大32 batch（8,192サンプル）で行う。
実スコアのevalも既定では各epoch末（1,000更新ごと）と最終epochに行い、
固定の未学習4seedについて各1024注文をgreedy実行する。
`eval_interval_epochs` を増やせば実スコアevalの間隔を変更できる。

各epoch末には以下も `metrics.jsonl` と標準出力へ保存する。

- train/validationのNLL、紙選択精度、予測actionの挿入位置精度（Finishを除く）、action完全一致率。
- 指定間隔と最終epochで、未学習seedの全1024注文をgreedy評価した絶対スコア、
  誤注文数、操作数、推論回数、推論時間、seed別スコア。
- 評価時の公式ビジュアライザ用入出力。

教師と同じ結果になる別の操作もあるため、完全一致率だけで判断せず、
`eval/score_mean`（低いほど良い）と誤注文数を重視する。

同じデータ・学習量・評価seedで幅などを変えて比較できる。

```bash
uv run python3 -m ahcrl.contests.ahc074.train_supervised \
  --config contests/ahc-074/configs/supervised_train.toml \
  --model-accumulator-dim 128 --model-hidden-dim 16 \
  --artifact-dir contests/ahc-074/artifacts/supervised_nnue128_16
```

保存ファイルは `checkpoint_latest.pt`、validation NLLが最良の
`checkpoint_best_nll.pt`、評価スコアが最良の `checkpoint_best_score.pt`。
途中再開は `--resume-dir RUN_DIR --epochs 40`。
再開も別runディレクトリへ保存し、最良checkpointを引き継ぐ。
同一checkpointを既存 `evaluate` で評価でき、PPOの `--init-checkpoint` にも渡せる
（`model_accumulator_dim`と`model_hidden_dim`はcheckpointと揃える）。

```bash
uv run python3 -m ahcrl.contests.ahc074.evaluate \
  --checkpoint RUN_DIR/checkpoint_best_score.pt \
  --seed-start 2000000 --num-seeds 4 --num-envs 4 \
  --output-dir contests/ahc-074/artifacts/final_evaluation
```

アーキテクチャ選択には既定の1000000番台、最後の確認には別の2000000番台などを使う。
教師も同じseedで比較できる。

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin evaluate_teacher -- --seed-start 2000000 --num-seeds 4 \
  --output-dir contests/ahc-074/artifacts/final_teacher_evaluation
```

## 動作確認

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- --num-seeds 4 \
  --output contests/ahc-074/artifacts/teacher_smoke.bin
uv run python3 -m ahcrl.contests.ahc074.train_supervised \
  --config contests/ahc-074/configs/supervised_smoke.toml
make contest-check CONTEST=ahc-074
uv run pytest tests/ahcrl/contests/test_ahc074_supervised.py
```

smoke設定は2 minibatchのみ、評価時の操作上限は1。パイプラインの検証専用であり、
モデル性能を比較する評価には使わない。本実験では操作上限384を使う。

2026-10-30の移行前のローカル測定:

- 付属100入力を対話用 `teacher` と公式 `tester` で実行し、すべて正常終了。
  testerを含む壁時計時間は平均0.047秒、最大0.061秒、平均絶対スコア52,245.53。
  2秒には十分余裕があるが、AtCoder上の実測値ではない。
- seed 1000000〜1000003の教師は公式採点で全件誤注文0、平均スコア52,379.75。
- 4seedから209,250サンプルを生成し、短い学習→評価→checkpoint保存を確認。
  この短い学習でモデルの強さはまだ検証していない。

2026-10-31のNNUE移行検証では、RTX 5070 Tiで既定の256/32次元を使い、
compiled BC→PPOへの重み読込→rollout・更新→全1024注文のsmoke評価→保存まで確認した。
差分推論はCPU/GPUとも全計算と照合し、compiled PPO backwardも参照実装の勾配と照合した。
smokeの短い学習ではモデルの実力や旧MLPに対するスコア改善は判断できない。
