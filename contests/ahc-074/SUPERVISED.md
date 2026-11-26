# AHC074: 階段状の紙とテーブル教師による模倣学習

添付されたRust解法を `rl-tools/src/teacher.rs` に組み込んでいる。
8窓×8グループに分け、各グループに階段状の紙9枚を使う。使用紙は72枚、残り120枚は穴。
窓の割り当て・グループ内の順番・色反転を焼きなましと幅4のビーム探索で最適化する。
操作方策は `staircase_policy.b64` の圧縮表（2,860状態×256目標）から読み込み、
見えている紙だけを動かす合法な挿入操作へ復元する。表の生成コードは提供されておらず、
最適性を保証するものではない。

## 探索の再現性

元解法の壁時計時間による打ち切りは廃止し、`design_iterations=40000` と
`design_beam_depth=4` の固定仕事量で探索する。商品一覧と設定が同じなら、
データ生成・学習時評価・PPOで同じ紙になる。未来の実注文は参照しない。
時間上限による打ち切りがないため、提出用の2秒制限への適合は別途確認が必要。

探索設定はデータheaderとcheckpointへ保存し、BC起動時に一致を検証する。
smokeは `design_iterations=32`、`design_beam_depth=0` を使用する。
本番データとsmokeデータは対応する設定で学習する。

## データ生成

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- --seed-start 0 --num-seeds 100 \
  --output contests/ahc-074/artifacts/teacher.bin
```

公式generatorの入力を公式Stateへ適用し、全1024注文を処理する。
各操作前の観測と行動を保存し、エピソード全体を公式parser/scorerで再検証する。
誤注文0・公式スコアと操作数の一致を必須とし、失敗時は公開しない。
生成中は `.partial`、完了後に指定名へrenameし、`.bin.json` に設定・操作数を記録する。

新形式は `A74TD004`、little endian。旧形式の読み込みや旧教師の選択肢はない。

- Header 32 bytes: magic 8、episode数 u64、design_iterations u64、design_beam_depth u64。
- Episode header 140 bytes: seed u64、sample数 u32、窓の割り当て U8[64]、色反転 U8[64]。
- Sample 99 bytes: order U8[8,9]、target U8[8]、global F32[4]、group U8[1]、action u16。

目標は窓の割り当てと色反転を適用済みの8ビット整数。
紙の模様は全グループ共通の階段構造なので、モデル入力へ繰り返し保存しない。
グループの処理順は環境が0→1→…→7に固定する。
行動は現在のグループの `paper*9 + depth` と、81のグループ終了（計82行動）。
グループ終了は紙操作を行わずに次のグループへ進み、グループ7の終了で公式Finishする。
空の操作列のグループにも終了サンプルを保存する。1注文につき終了は8サンプル。
紙操作が上限へ達した場合は、途中のグループでも注文全体を強制Finishする。

目標に途中で一致しても、テーブルが指定した並びまで操作を続けてからグループ終了する。
これにより次注文への教師の状態遷移を維持する。終了判断もBC/PPOで学習するが、
どのグループを処理するかは学習対象にしない。

## BCとPPO

```bash
uv run python3 -m ahcrl.contests.ahc074.train_supervised \
  --config contests/ahc-074/configs/supervised_train.toml
```

`staircase_local_nnue_v1` のpolicyへ、現在グループの合法行動mask付き82行動logitsの
交差エントロピーを適用する。criticはBCでは学習しない。
actorは現在グループの観測だけを選び、全グループ共通のNNで処理する。
特徴は目標で条件付けした隣接関係10個、目標1個、
各窓の見えている紙・表示色・目標色8個の計19個。グループID特徴は使わない。
グループ終了headには局所hiddenとglobal特徴を渡す。
criticは全グループhiddenの平均・現在グループhidden・global特徴を使う。
PPOのlog probability、entropy、ratioもBCと同じ82択の分布から計算し、
グループ間のsoftmaxやグループ選択の損失は存在しない。
FP32で学習し、既定optimizerはModula、AdamWも選択可能。

1 epochは `steps_per_epoch × batch_size` 個の復元抽出で、データ全体の1巡ではない。
本番configは20 epoch×5,000更新、batch size 256。
train/validationはseed単位に分割し、評価seedを両方から除く。
`split.json` に分割とデータSHA256を記録し、再開時も一致を検証する。
W&Bの横軸は `train/optimizer_steps`。`train/env_steps` は抽出したサンプル数で、
評価環境のstep数は `eval/env_steps` に別記する。

各epoch末にvalidation NLL、紙・深さ・行動の一致率を保存する。
`eval_interval_epochs` ごとと最終epochには未学習seedの全注文を実行して、
公式スコア・誤注文・操作数・成功率・推論時間・ビジュアライザ用入出力を保存する。
本番configの評価は300seed。推論時も各グループの終了を明示的に選択する。

保存先は `checkpoint_latest.pt`、`checkpoint_best_nll.pt`、`checkpoint_best_score.pt`。
再開は `--resume-dir RUN_DIR --epochs 40`。
旧4窓モデルや649行動モデルのcheckpointは使用しない。

```bash
uv run python3 -m ahcrl.contests.ahc074.train_ppo \
  --config contests/ahc-074/configs/ppo_train.toml \
  --init-checkpoint RUN_DIR/checkpoint_best_score.pt

uv run python3 -m ahcrl.contests.ahc074.evaluate \
  --checkpoint RUN_DIR/checkpoint_best_score.pt \
  --seed-start 2000000 --num-seeds 4 --num-envs 4 \
  --output-dir contests/ahc-074/artifacts/final_evaluation
```

モデル幅と探索設定をBC/PPOで揃える。PPOも同じ紙・観測・82行動・固定グループ順を使う。
`evaluate --baseline` は可視の不一致紙を奥へ送る単純な比較方策。
テーブル教師自体の評価はRustの `evaluate_teacher` を使う。

## 動作確認

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin generate_teacher_data -- --num-seeds 3 \
  --design-iterations 32 --design-beam-depth 0 \
  --output contests/ahc-074/artifacts/teacher_smoke.bin
uv run python3 -m ahcrl.contests.ahc074.train_supervised \
  --config contests/ahc-074/configs/supervised_smoke.toml
make contest-check CONTEST=ahc-074
uv run pytest tests/ahcrl/contests/test_ahc074_model.py \
  tests/ahcrl/contests/test_ahc074_supervised.py \
  tests/ahcrl/contests/test_ahc074_train_ppo.py
```

smokeは2 minibatchと短い操作上限による接続確認で、学習性能を示す実験ではない。

## 2026-11-01: 固定グループ順への移行

グループ間でsoftmaxしていた649行動のBC/PPOを廃止し、現在のグループ内だけの
82行動を学習する。データは `A74TD004` に変更した。
既存の `A74TD002` 本番500seedとsmoke3seedは、操作列を変えず、
各グループ終了サンプルを挿入して移行した。紙設計と公式操作数は維持する。
旧形式や旧checkpointから学習をresumeする互換処理は用意していない。
