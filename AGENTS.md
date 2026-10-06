# このプロジェクトについて AHCRL-Meta

AHCをRLで優勝しよう。　お前次第だ。

様々なAHCについて取り組もう。その中で、共通化できる部分は共通化していきたい。
ただ、現在 (2026/06/30) は試行錯誤をしている段階だ。

## 多くのAHCプロジェクトで共通すること

- Pythonではuvを使った依存関係の管理をする

## コード編集後

format/lint/typecheck/testなどをしてください。詳細はMakefile

## torch.compile と低精度の max pooling

BF16/FP16 の `amax` を学習経路に入れる場合は、[備忘録](docs/torch_compile_max_pooling.md)を参照する。
Inductorの融合・丸め省略で最大値とbackwardの一致判定が食い違い、勾配がNaNになることがある。
max集約はFP32で行い、必要なら結果を元のdtypeへ戻す。forwardだけでなくcompiled backwardも検証する。

## pueueの環境変数

- 通常の `pueue` は `~/.local/bin/pueue` の保護ラッパーを使う。実装は `scripts/pueue_safe.py`。
- ラッパーは秘密情報らしい名前の環境変数を除外し、`status/log --json` の `envs` の値をマスクする。
- 元の `~/.cargo/bin/pueue` は環境変数を含むJSONを返す。JSON全体や環境変数の値をツール出力に出さない。必要な状態項目だけ抽出する。
- APIキーをジョブのコマンド文字列・labelへ直接埋め込まない。
