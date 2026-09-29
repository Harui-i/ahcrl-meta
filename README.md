# ahcrl-meta

## 開発コマンド

Python の開発用コマンドは `make` 経由で実行できます（依存関係は `uv` が管理します）。

```bash
make ruff          # lint
make pyright       # 型検査
make test          # テスト
make check         # 上記とフォーマット検証を一括実行
make format        # コードを整形
```

## 新しいAHCの初期化

共通のディレクトリ、PPO設定、Pahcer設定、TorchScript/C++評価の雛形を作るには、例えば次を実行します。

```bash
make contest-init ahc068
```

公式toolsは自動取得せず、`contests/ahc-068/tools/` に配置します。URLを明示的に指定したい場合だけ、次のように実行できます。

```bash
make contest-init ahc068 TOOLS_URL="https://example.invalid/tools.zip"
```

既存ファイルは上書きされません。問題文、公式tools、環境・行動定義、モデル、PPOエントリポイントはコンテストごとに実装します。

## PPO-EWMA

このリポジトリの標準方策最適化は PPO-EWMA です。AHC061/063 と
`make contest-init` で生成する設定は、`proximal_ewma = true` と
`proximal_ewma_com = 256.0` を明示します。通常 PPO との比較実験に限り、
`--no-proximal-ewma` で無効化できます。既存 run を resume する場合は、保存済みの
`config.json` が優先されるため、過去の通常 PPO run の再現性は維持されます。

## Torch Modula実験

PPOの既定optimizerは従来どおりAdamWです。AHC061/063で、モデルに宣言された自然な
重み幾何を使うhybrid optimizerを試すには、設定の`[training]`で次を指定します。

```toml
optimizer = "modula"
weight_decay = 0.000001
modula_momentum = 0.95
modula_nesterov = false
modula_diagnostics_interval = 100
modula_initialize = true
modula_project = false
```

`modula_initialize`と`modula_project`は独立に切り替えられます。Modula weightには
[Hello GPT](https://docs.modula.systems/examples/hello-gpt/) と同じEMA momentum
`m = beta * m + (1 - beta) * gradient`を使い、`dualize(m)`を更新方向にします。
既定ではNesterovと更新後の重み再投影を無効にし、
`weight = (1 - lr * weight_decay) * weight - lr * dualize(m)`で更新します。
weight decayは各設定の値を使います。初期化時の投影は引き続き有効です。
`modula_nesterov = true`では`(1 - beta) * gradient + beta * m`をdualizeし、
`modula_project = true`では更新後のModula weightを再投影できます。
dualizationにはJiachengの固定six-step Newton--Schulzを適用します。
反復回数は設定項目ではありません。bias、normalizationのaffine parameter、LayerScaleは
Adamのmomentで方向を推定し、RMS自然ノルムへ正規化して同じglobal learning rateで
更新します。これらbounded parameterの範囲への投影は、`modula_project`によらず
常に有効です。通常Convはgroupごとにkernelを
行列化し、depthwise Convはchannelごとのfilterとして扱います。このConv幾何は空間を
含む厳密な畳み込み作用素ノルムではなく、最適化実験用のkernel-matrix近似です。
高コストな直交性・spectral norm診断は`modula_diagnostics_interval` optimizer stepごとに
計算します。

Modula optimizerの保存形式はv5です。EMAへの変更前のv4以前のoptimizer stateは
resumeできません。旧チェックポイントはモデル重みのみ読み込んで、新しいoptimizerで
学習を開始してください。

新しいtrainable layerを追加する場合は`ModularLinear`などの意味付きModuleを使うか、
AdamW対象として明示的に登録する必要があります。未分類のtrainable parameterがある
モデルではModula optimizerの構築が失敗します。

接続構造も明示します。`nn.Sequential`は直列として扱いますが、`ModuleDict`、
`ModuleList`、独自の複合Moduleは、`modula_node(prefix)`で配分グラフを宣言しないと
エラーになります。モデル全体には`modula_graph()`も使えます。未知の演算を
パラメータなしのbondと推測することもありません。
並列headは`ModulaGraphNode("parallel", ...)`で宣言し、登録順を入れ替えても
名前ごとの`target_norm`が変わらないことをテストします。
直列のsensitivityは積、並列は和になるため、並列headを直列として宣言すると
Encoderと先頭headへの更新配分が極端に小さくなる場合があります。
既存モデルの明示宣言は従来の配分順を維持しており、forwardの接続構造全体を
自動推論・検証しているわけではありません。
