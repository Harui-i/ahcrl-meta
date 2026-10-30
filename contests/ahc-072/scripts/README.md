# Scripts

## TorchScript提出用C++のexport

チェックポイント内のconfigとactor重みから、CPU FP32のTorchScriptをbase91で
埋め込んだ単一のC++ファイルを生成する。criticは埋め込まない。
LibTorchを使えるC++環境でコンパイルする（通常のC++だけではコンパイルできない）。

```bash
uv run python3 contests/ahc-072/scripts/export_torchscript_submit.py \
  --checkpoint contests/ahc-072/artifacts/ppo/run_20261005_012647/checkpoints/step_623902720.pt \
  --temperature 1.0 \
  --output contests/ahc-072/artifacts/ppo/run_20261005_012647/submit.cpp
```

- `--temperature`: 出発点と条件付きジャンプの両方に適用するsampling温度。
  0ならそれぞれargmax、正の値なら合法手のみのsoftmax sampling。
  省略時はcheckpointの `eval_temperature`（未保存なら0）。
- `--max-operations`: 操作上限（1〜100000）。省略時はcheckpointの
  `eval_max_operations`、`max_operations`、公式上限100000の順で選ぶ。
  指定checkpointの既定値は4096。
- `--seed`: C++に埋め込むsampling乱数seed。既定値0。
- `--output`: 省略時はcheckpointと同じディレクトリの `<stem>_submit.cpp`。

合法手判定、反転ジャンプ、出発点・着地点の帰巣、最新の行動から順に並べた履歴を
C++で再現する。出発点の選択後に共有contextを再利用して条件付きheadを実行する。
履歴はcheckpointの `model_history_length` に合わせる。
FP32推論とC++の乱数生成器を使うため、学習時のBF16推論やPython評価と完全に同じ
行動列になることは保証しない。生成CPPのサイズと実行時間は提出環境で別途確認する。

## q4量子化

`--quantized-q4` を加えると、AHC061と同じ128要素ごとの符号付き4bit量子化を使う。
scaleはFP16、2048要素未満の重み・biasはFP16で保存する。CNN・attention・embedding・
履歴のactorパラメータを対象とし、座標やaction layoutなどのbufferは元の型を保つ。

```bash
uv run python3 contests/ahc-072/scripts/export_torchscript_submit.py \
  --checkpoint contests/ahc-072/artifacts/ppo/run_20261005_012647/checkpoints/step_623902720.pt \
  --quantized-q4 --temperature 1.0 \
  --output contests/ahc-072/eval/main.cpp

cd contests/ahc-072/eval
pahcer run -c "20261005_012647 q4 temp=1"
```

重みを除いたTorchScript graphと量子化パラメータを一緒に埋め込む。
C++起動時に重みをFP32へ復元してgraphに設定し、`conditional` を残してfreezeする。
推論演算はFP32なので、q4は提出ソースのサイズを削減する形式であり、
4bit演算による高速化は行わない。量子化によって方策の出力は変わる。
`--output` 省略時は `<checkpoint stem>_submit_q4.cpp` に保存する。
