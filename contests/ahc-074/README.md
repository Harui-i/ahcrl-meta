# AHC074 NNUE・PPO・模倣学習

固定の紙設計に合わせたNNUEの操作方策を、PPOまたはBehaviour Cloningで学習する。
actorとcriticはencoderを含め完全に独立し、評価でcriticは実行しない。
旧MLPは削除した。旧checkpointは読み込めないため、NNUEで学習し直す。
提出用のnative推論・量子化・モデル書き出しは今回の実装に含まない。

## 学習・再開

```bash
uv run python3 -m ahcrl.contests.ahc074.train_ppo \
  --config contests/ahc-074/configs/ppo_train.toml

uv run python3 -m ahcrl.contests.ahc074.train_ppo \
  --config contests/ahc-074/configs/ppo_smoke.toml

uv run python3 -m ahcrl.contests.ahc074.train_ppo \
  --resume-dir contests/ahc-074/artifacts/ppo/<run> \
  --total-steps 40000000
```

Modula、固定lr=0.0005、weight decay=0、momentum=0.95、Nesterovなし、
専用初期化あり、projectionなし。lrは現行AHC072 PPO設定を参考にした初期値で、
schedulerは使用しない。PPO-EWMAのcenter of massは256、gamma=1。
W&Bの専用projectは`ahcrl-meta-ahc074`で、オンライン学習の初回initで作成される。
smokeではW&Bを無効にする。

resumeは新しいrunへ分岐し、元runには書き込まない。モデル・optimizer・FP32 master
weights・EWMA・報酬scale・乱数・seed cursor・累積step/updateを復元する。
途中の重ね順は保存せず、未使用seedの新しいエピソードから始める。
`total_steps`は継承したstepを含む目標値で、rollout単位に切り上げる。
モデル、紙設計、学習率、rollout長のresume時変更は受け付けない。
`--init-checkpoint`は重みのみ読み込み、学習状態は新規にする。

## 紙と環境

- `frequent_four`: ID 0–63は4窓ずつ16組×4枚の追加紙。各組で商品一覧の
  頻出4模様を使い、同頻度はビット値の昇順で決める。その他の窓は穴。
- ID 64–191は各窓の白・黒の基本紙。`64+2*j+color`の番号で、
  対応窓だけ非透明。`basic`設計では追加64枚を全て穴にする。
- 基本紙により全商品を表示できる。比較用方策は露出する追加紙を下へ送り、
  不一致窓の基本紙を下へ送る。各注文128操作以下で復旧する。
- 公式toolsのgenerator・State::apply・scoreを使用する。未来の注文は観測しない。
  注文一致で自動終了し、重ね順を維持して次の注文へ進む。全1024注文で終了。
- 行動は `group*144+local_paper*12+local_depth`、終了は2304（計2305行動）。
  異なる4窓グループの相対順序は表示に影響しないので、各グループ内の12挿入位置へ
  集約する。Rust環境が公式の紙番号・挿入位置へ復元する。policyは露出する紙だけを
  動かし、グループ内の順序が変わらない挿入をmaskする。終了では不一致注文も諦められる。
- 報酬は操作−1、失敗−384に、`shaping_coef*(Phi(next)-Phi(current))`を加える。
  Phiは現在の目標との不一致数の負値、エピソード終端は0。注文境界でも次の
  targetのPhiを使うため、gamma=1で補助報酬の総和は初期状態による定数となる。

既定の`max_moves_per_order=384`は公式上限。smokeのみ4にして、全1024注文の
評価を短く実行する。smokeのスコアは通常設定との性能比較には使わない。
`shaping_coef=0`で補助報酬を無効化できる。

## モデル

既定は `architecture="nnue_v1"`、`accumulator_dim=256`、`hidden_dim=32`。
観測は各グループの紙模様・並び（各U8[16,12]）、目標（U8[16]）、
全体特徴（F32[4]）の計416 bytes。未来の注文は使わない。

各4窓グループを31個の疎な特徴IDへ変換する。目標で条件付けた隣接紙の組、
紙IDと模様、目標、グループID、各窓の見えている紙・色を使う。特徴語彙は7728。
Embeddingを加算し、`1/sqrt(31)`でscale、[0,1]へclampしてから、
小さい256→32→144 headでそのグループの全操作を採点する。
16グループの2304 logitsと、hiddenの平均・全体特徴から作るFinish logitを合わせ、
単一のCategorical分布を作る。BCもPPOも同じ分布を使用する。

actorとcriticはEmbeddingから独立。criticは同じ特徴構成のtowerと独自のvalue headを持つ。
パラメータとaccumulatorはFP32。学習時は毎回全特徴を計算し、CUDAではTritonの
疎なEmbedding集約・backwardを使う。`compile=true`で学習と推論の特徴・head等をcompileする。

rollout・評価ではEmbedding和、hidden、グループ別logitsをcacheする。
並べ替えでは消えた特徴を引き、新しい特徴を加え、変化したグループだけheadを更新する。
目標や紙の変更は対象グループを全再計算し、optimizer更新後はcacheを破棄する。
CUDAの差分更新とheadはTritonで融合。CPUにも同じ計算の差分経路があるが、
PyTorch実装の速度は実験用native C++のµs測定値とは異なる。

## 評価

```bash
uv run python3 -m ahcrl.contests.ahc074.evaluate \
  --checkpoint contests/ahc-074/artifacts/ppo/<run>/checkpoint_latest.pt \
  --seed-start 1000000 --num-seeds 4 --num-envs 4 \
  --output-dir contests/ahc-074/artifacts/eval/policy

uv run python3 -m ahcrl.contests.ahc074.evaluate \
  --baseline --paper-design basic \
  --output-dir contests/ahc-074/artifacts/eval/basic

uv run python3 -m ahcrl.contests.ahc074.evaluate \
  --baseline --paper-design frequent_four \
  --output-dir contests/ahc-074/artifacts/eval/frequent_four
```

評価は差分cache付きバッチ推論で、greedyが既定。
実行中は固定batchを保ち、完了済み環境のactionは無視する。`--temperature`でsamplingへ変更できる。
checkpoint評価は紙設計・操作上限をcheckpointから引き継ぐ。
基本紙の比較方策を`--baseline --checkpoint ...`で評価すると、同じ設定で比較できる。

学習runの`metrics.jsonl`、`evaluations.jsonl`とW&Bへ公式コスト、失敗注文数、
操作数、推論回数、処理時間を保存する。単独評価は`evaluation.json`へ保存する。
学習の`episode/order_success_count_{mean,min,max,std,sum}`と
`episode/order_success_rate_{mean,min,max,std}`は、そのrollout中に終了したケースのみを
集計する。成功数は処理注文数−失敗注文数、成功率は0〜1。終了ケースがないrolloutでは
これらの値を記録しない。`sum`はそのrollout内の合計で、学習開始以来の累積ではない。
可視化用の入力・操作列は`evaluations/step_<step>/{in,out}/`に保存する。
学習seedは既定0以降、評価seedは1000000以降。

## 検証

```bash
make check
make contest-check CONTEST=ahc-074
```

Pythonテストには実際のInductor compiled backwardと、短い学習・resumeを含む。
Rustテストでは全1024注文の比較方策を公式scorerでも採点して照合する。
Pythonでは差分推論と全計算の一致、独立actor/criticの勾配、compiled backward、
BCの保存・再開と教師観測の環境再生も検証する。

## 固定紙の模倣学習

Rustのルールベース教師・教師データ生成・教師あり学習とアーキテクチャ比較は
[模倣学習ガイド](SUPERVISED.md)を参照。既存PPOと同じpolicyを学習し、
checkpointをPPOの初期重みや既存評価に利用できる。

## 推論速度の調査

CPU/GPU、compile、局所NNUE型試作の速度比較と150seed評価の結果は
[推論速度の調査](experiments/PERFORMANCE.md)を参照。

NNUE型のCPU/GPU throughputとbatch 8192までの追加測定は
[NNUE scaling調査](experiments/NNUE_SCALING.md)にまとめた。

これらの速度調査は移行前の試作を測定した履歴で、本番NNUEの性能保証ではない。
