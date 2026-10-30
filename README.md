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

AHC061/063のPPOの既定optimizerはAdamWです。モデルに宣言された自然な
重み幾何を使うhybrid optimizerを試すには、設定の`[training]`で次を指定します。

```toml
optimizer = "modula"
weight_decay = 0.0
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
全学習config/defaultのweight decayは0です。初期化時の投影は引き続き有効です。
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

Modula optimizerの保存形式はv6です。mass/sensitivity配分を廃止したv6では、
v5以前のoptimizer stateはresumeできません。旧checkpointはモデル重みのみ読み込み、
新しいoptimizerで学習を開始してください。モデルのパラメータ名・形状は維持しています。

新しいtrainable layerには`ModularLinear`などの意味付きModuleを使うか、
`mark_bounded_rms_parameter` / `mark_bounded_diagonal_parameter`でgeometryを宣言します。
未分類のtrainable parameterがあるモデルではModula optimizerの構築が失敗します。
共有パラメータは一度だけ登録し、`requires_grad=False`のパラメータは更新しません。

mass/sensitivityによる配分と接続graphは廃止しました。`nn.Sequential`、`ModuleDict`、
`ModuleList`、独自の複合Moduleを通常どおり使えます。各層のgeometryが返す単位方向を
同じglobal lrで更新します。既存Modula config/defaultのlrは参照方向でのモデル全体の
更新RMSに合わせて換算済みです。算定方法と全換算値は
[lr移行記録](docs/modula_lr_migration.md)を参照してください。
