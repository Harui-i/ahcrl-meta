# AHC074 PPO

固定の紙設計と、CNNを使わない小型MLPの操作方策を学習する。
actorとcriticはencoderを含め完全に独立し、評価でcriticは実行しない。
提出用C++への書き出しは今回の実装に含まない。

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
- `action=paper*192+depth`。終了は36864。露出する紙の全192挿入位置を扱い、
  現在と同じ位置への合法な移動も残す。終了行動では不一致の注文も諦められる。
- 報酬は操作−1、失敗−384に、`shaping_coef*(Phi(next)-Phi(current))`を加える。
  Phiは現在の目標との不一致数の負値、エピソード終端は0。注文境界でも次の
  targetのPhiを使うため、gamma=1で補助報酬の総和は初期状態による定数となる。

既定の`max_moves_per_order=384`は公式上限。smokeのみ4にして、全1024注文の
評価を短く実行する。smokeのスコアは通常設定との性能比較には使わない。
`shaping_coef=0`で補助報酬を無効化できる。

## モデル

隠れ幅32、隠れ2層、内積次元16が既定。非学習の特徴計算で色・穴・露出・位置・
目標との一致状況を16特徴へまとめ、共有MLPで各紙を符号化する。
その平均と注文進捗からqueryを作り、紙keyとの内積で紙または終了を選ぶ。
選んだ紙に対して192挿入位置の表示と露出を正確に計算し、一致数の変化や
新たに見える／隠れる窓の集計を16特徴として別のMLPと内積で評価する。
二段階の対数確率を合算してPPOへ渡す。

criticは独立した紙encoder、mean/max集約、value headを持つ。
max集約はFP32で行う。モデルのパラメータはFP32。
`compile=true`ではPPO更新のactorとcritic、およびrolloutのcriticをInductorでcompileし、
actorのrollout samplingはeagerで行う。小さいモデルでも観測転送・特徴計算・
候補評価が負荷になり得るため、学習と固定seed評価の時間内訳を記録する。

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

評価はgreedyが既定。`--temperature`でsamplingへ変更できる。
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
