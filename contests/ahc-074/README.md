# AHC074

8窓×8グループ、各9枚の階段状の紙と、事前計算されたテーブル教師を使う。
使用紙は72枚で、残り120枚は穴。商品一覧に合わせて窓の割り当てと色反転を
焼きなまし・ビーム探索で決定する。探索は固定回数で再現可能にする。

## 教師データと学習

データ生成、`staircase_local_nnue_v1` による教師あり学習、PPOへの接続、
データ形式と実行例は [SUPERVISED.md](SUPERVISED.md) を参照。
旧4窓方式の教師・データ形式・学習モデルへの互換性はない。

環境は公式toolsのState・generator・parser・scorerを利用する。
観測は `order U8[8,9]`、正規化した `target U8[8]`、`global F32[4]`、現在の `group U8[1]`。
グループの処理順は環境が0→1→…→7に固定する。BC/PPOともに、現在グループ内の
紙・挿入深さ81操作とグループ終了の82択だけを学習する。
グループ終了で次へ進み、グループ7の終了で注文を確定する。
紙操作が上限に達した場合は注文全体を強制終了する。
報酬は公式コスト差と表示不一致数のpotential差から計算する。

actorは現在グループだけの19個の疎特徴を加算し、actorとcriticは独立した重みを使う。
CPU/GPUの差分推論を持ち、学習時は勾配付きの全特徴加算を行う。
既定はaccumulator_dim=256、hidden_dim=32、FP32、Modula。

## PPOのrollout

rollout中に終了した環境は停止し、残りの環境だけを進める。終了後のパディングは
loss・advantage正規化・報酬スケーリング・学習ステップ数から除外する。
全環境が終了したらrolloutを早く切り上げ、次のrollout前に終了済み環境だけを
まとめてリセットする。rollout途中にはdesign探索を行わない。
`rollout_steps`は収集ステップ数の上限で、未完了のepisodeは次のrolloutに持ち越す。
`rollout/padding_fraction`で無効データの割合、`timing/reset_seconds`で一括リセットの
待ち時間を確認できる。

## 教師の評価

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin evaluate_teacher -- --seed-start 1000000 --num-seeds 20
```

対話実行用は `teacher` binary。第1引数に焼きなまし回数（既定40000）、
第2引数にビーム深さ（既定4）を指定できる。入力の実注文を先読みしない。

```bash
cargo build --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml --bins
contests/ahc-074/tools/target/release/tester \
  contests/ahc-074/rl-tools/target/release/teacher \
  < contests/ahc-074/tools/in/0000.txt > /tmp/ahc074-teacher.out
```

固定回数探索は提出の2秒制限に合わせた時間打ち切りをしない。
データ生成と学習の再現性を優先した実装で、提出時の時間制限は別途検証する。

## 検証と過去の調査

```bash
make contest-check CONTEST=ahc-074
uv run pytest tests/ahcrl/contests/test_ahc074_model.py \
  tests/ahcrl/contests/test_ahc074_supervised.py \
  tests/ahcrl/contests/test_ahc074_train_ppo.py
```

過去の4窓方式の測定は `experiments/TEACHER_SEARCH.md`、
`experiments/PERFORMANCE.md`、`experiments/NNUE_SCALING.md` に履歴として残す。
現在のモデル・教師の性能を示す測定ではない。
