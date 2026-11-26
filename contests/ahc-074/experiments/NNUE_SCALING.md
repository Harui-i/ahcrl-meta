> 履歴: 廃止した4窓方式の試作の測定記録。旧データ専用のGPU/dense benchmarkスクリプトは削除済み。

# NNUE型のCPU/GPUスケーリング調査（2026-10-31）

> 過去の速度調査。現在のPPO・BCは[本番NNUE](../README.md#モデル)へ移行済み。
> 以下の「現行／既存モデル」は調査当時の旧MLPを指す。本番NNUEは31特徴・FP32で、
> この量子化試作とは特徴・重み・実装が異なる。以下のµs/throughputを本番へ直接適用できない。
> 旧MLPと専用ベンチマークは削除したため、旧MLPの再測定コマンドは利用できない。

## 結論

AHC074の固定紙に合わせた局所NNUE型では、CPU 1 threadの低レイテンシと、
GPU上の大batch推論・学習は両立できる見込みが強い。
速度試作はCPU 1 threadで約1〜2µs/判断、全CPUを使う独立処理で最大約590万判断/s、
GPU常駐で約2,070万判断/s、差分packetの転送込みで最大約1,720万判断/sとなった。

batch 512/1024/4096/8192まで実測した。今回の比較ではbatchを増やして
現行MLPが逆転する現象はなかった。同じNNUE重みをdense GEMMで計算する直接比較でも、
batch 8192で疎な集約がFP16 GEMMより約6.2倍速かった。

これは未学習モデルの速度検証であり、教師模倣精度やコンテストスコアの比較ではない。
本番のpolicy、PPO、evaluateは変更していない。

## 前提・測定の数え方

- CPU: AMD Ryzen 5 8600G（6 core / 12 thread）。GPU: RTX 5070 Ti。
- PyTorch 2.12.1+cu130、Triton 3.7.1。モデルは前回と同じ形状、約257.7万パラメータ。
- 入力側の99.5%がEmbedding。CPUとGPU inferenceはint16のEmbedding、int32 accumulator、FP32 head。
- headは256→32→144。各グループの12枚×12挿入位置を採点し、合法性maskを適用する。
- 固定の4窓×16グループを使い、1操作で変化したグループのheadだけを再計算する。
  他の15グループは出力をcacheする。注文で目標が変わったグループは全再計算する。
- 「1 inference」は1環境のgreedy actorの判断。局所head 1回の意味ではなく、
  目標変更時の追加head評価と16グループ間の選択も含む。
- CPUは教師の実軌跡から異なる開始位置を選び、各ケース128操作を進める。
  初期状態の準備は測定外。初期位置を全ケース同じにした前回測定から改善した。
- GPUは同じ実軌跡から抽出したbefore/after状態で、差分更新と注文変更を再現する。
  head更新数はbatch 1024で平均1.34グループ/判断、8192で平均1.28グループ/判断。
- GPU測定は固定fixtureを繰り返すmicrobenchmarkで、モデルが次の状態を作る実rolloutではない。
- CPU/GPUは同じ形状・特徴・数学だが、固定乱数重みの生成器は異なる。
  厳密に同じ重みでの比較は後述のGPU sparse対denseで行った。
- すべて3区間の中央値。小さな値はクロック・OS scheduling等で変動する。

## CPU 1 thread: AtCoderを想定した速度の目安

ローカルCPUで命令セットを変えて測定した。AtCoder実機での測定ではない。

| build | 1ケースを連続処理 | throughput |
| --- | ---: | ---: |
| `-march=native` | 0.97µs/判断 | 約103万/s |
| `-march=x86-64-v3`（AVX2） | 1.18µs/判断 | 約85万/s |
| `-march=x86-64 -mtune=generic` | 1.95µs/判断 | 約51万/s |

いずれも `-O3 -ffast-math`。FP32 headのSIMD化を許している。
GPUからCPUへ学習済み重みを移した際の量子化誤差やaction一致は未検証。

1ケース5万回ならNN計算部分は約0.05〜0.10秒という概算になる。
公式状態遷移・I/O・actionのglobal座標への変換等は別であり、提出プログラム全体の実測ではない。
最初の全head初期化も別途必要。

## CPU: 6/12 threadとGPUのthroughput

下表の単位は **百万inference/s**。
CPUは各stepでbatch全体が揃う同期バッチ。GPUはCUDA Graphと専用Triton kernelを使う。
転送列は準備済みCPU packetのH2DとactionのD2Hを含む。
CPU packetの生成、ゲーム環境の遷移、IPC、critic、sampling/logprob計算は含まない。

| batch | CPU 1t | CPU 6t | CPU 12t | GPU常駐 | GPU転送込み |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150 | 0.89 | 3.63 | 0.54 | 10.00 | 4.44 |
| 512 | 0.78 | 4.22 | 3.02 | 14.42 | 7.46 |
| 1,024 | 0.83 | 4.26 | 2.54 | 18.39 | 11.36 |
| 4,096 | 0.69 | 3.52 | 3.49 | 20.73 | 16.10 |
| 8,192 | 0.67 | 2.86 | 2.18 | 20.36 | 17.15 |

全12 threadが常に最速ではない。6 threadの同期batchは1024で約426万/sだが、
12 threadでは約254万/sだった。SMT、barrier、cache容量の影響を受ける。
8192ではCPUの同期throughputが下がる一方、GPUは約2,000万/sを維持した。

各ケースの128操作を独立して進め、stepごとの全体barrierを外すと:

- CPU 6 thread、batch 4096: 約544万/s。
- CPU 12 thread、batch 4096: **約588万/s**。

CPUでNNも環境もnative実行し、rollout blockの終わりだけ揃える方式に対応する測定。
現在のRustVecEnv/PPOをこの方式へ改造した結果ではない。

## GPU latencyと現行NN

単位はms/バッチ。GPU常駐同士を比較する。
現行NNは学習済みcheckpoint、NNUEは未学習試作なので、同等スコアの比較ではない。

| batch | NNUE GPU常駐 | NNUE転送込み | 現行NN compile GPU常駐 |
| --- | ---: | ---: | ---: |
| 150 | 0.0150 | 0.0338 | 0.159（前回） |
| 512 | 0.0355 | 0.0686 | 0.389 |
| 1,024 | 0.0557 | 0.0901 | 0.752 |
| 4,096 | 0.1976 | 0.2543 | 4.113 |
| 8,192 | 0.4023 | 0.4776 | 未測定 |

現行NNのbatch 150だけは前回調査の値を参照し、今回再測定していない。

batch=1ではGPU常駐でも約6.3µs、転送込み約27µsとなり、CPU nativeの約1〜2µsより遅い。
CPU提出はCPU向け差分経路、GPU rolloutはbatch経路、と使い分ける設計が適する。

GPU throughputが2,000万/sでも、単独の判断レイテンシが50nsという意味ではない。
8192件の結果が揃うまで約0.40msかかっている。

## GPUで行った最適化

### 1. 疎なfeature transformerの融合

`F.embedding(...).sum(...)` の大きな中間tensorを作らず、Tritonで必要な14行だけを集約する。
CPU inferenceと同じ量子化tableをint32で集約する。連続状態では高々6行の加減算を使う。

### 2. 変更グループだけを処理するkernel

グループごとにdirtyを判定し、必要ならEmbedding更新、clipped ReLU、
256→32→144 head、合法性mask、グループ内argmaxまで1つのkernelで処理する。
別の小さなkernelで16グループ間のargmaxを取る。
目標変更によるfull refreshも同じkernelで扱う。

単なるFT単体の計測ではない。cacheを使わず全16グループを毎回評価すると、
batch 8192では約3.7ms、約222万/sまで下がる。
今回の約2,000万/sには、問題の局所性と出力cacheの効果が大きい。

### 3. 差分packet転送

最初は全グループ分のfeature indexとmaskを送り、約1,168 bytes/判断だった。
CPU側で以下を1本のpacketにまとめた:

- 動かしたグループとその合法性bitmap。
- 高々6個のEmbedding差分indexと符号。
- dirty/refresh bitmap。
- 目標変更したグループだけの再構築用feature index。

batch 8192で約9.57 MB→約0.73 MB、平均約89 bytes/判断へ削減した。
転送込みthroughputは約746万/s→約1,715万/sになった。
packetの内容からGPU側でrefresh行を直接参照し、別のunpack kernelは使わない。

現在のRust環境はこのpacketをまだ出力しない。Pythonでpacketを構築する時間も表の測定外。
本番統合ではRust側でこの局所差分を生成し、固定紙・accumulator・出力cacheをGPUに保持する必要がある。

## 同じ重みをdense GEMMで計算するとどうなるか

比較対象は完全に同じNNUEネットワーク。
疎な入力14 indexをone-hot/count行列へ展開し、最初の層をdense GEMMで計算した。
入力行列の構築は測定外にしてdense側に有利な条件にした。
FP16 GEMMはTensor Coreを利用し、headはFP32のままにした。
量子化tableの値はFP16でも表現でき、clipped FT出力と最終logitsを参照実装と照合した。

下表は**1局所グループ/行**の全再計算時間で、16グループを含む環境判断の時間ではない。

| group rows | sparse専用FT | dense FP16 GEMM | dense FP32 GEMM | FP16/sparse時間比 |
| --- | ---: | ---: | ---: | ---: |
| 512 | 0.0180 | 0.0472 | 0.1165 | 2.63× |
| 1,024 | 0.0166 | 0.0716 | 0.2285 | 4.30× |
| 4,096 | 0.0434 | 0.2699 | 0.7199 | 6.21× |
| 8,192 | 0.0867 | 0.5407 | 1.4488 | 6.24× |

FT入力は10,016次元中14個が有効で、約0.14%の密度。
この条件では8192行でもsparse側の優位性が残った。
「NNUEなら必ずGPUで遅い」「大batchなら必ずdenseが勝つ」のどちらにも当てはまらない。
一方、小さな入力の別MLP等、あらゆる普通のNNより速いと示したわけではない。

## GPU学習: 差分更新を使う必要はない

シャッフルした独立サンプルに対して、疎なFTを毎回全再計算して学習する。
CPU inferenceと同じモデルを、GPU学習では別の計算経路で扱える。
重みが更新された後は、rollout用のaccumulator/output cacheを再構築する必要がある。

- `SparseSum` はcustom autogradで、forwardに専用gather-sum kernelを使う。
- backwardはfeature indexへのatomic addで重み勾配を集約する。
- FT/MLP/損失のgradientはFP32。headを含め新しい学習済みネットワークは作成していない。
- 目標は、教師が選んだグループを与えた条件付き144-class BC。
- AdamW、lr=0.0005、weight_decay=0、fused/capturable、CUDA Graph。
- 表はforward＋backward＋optimizer更新を含む。データ供給は含まない。

| group samples/batch | 専用FT・全更新ms | 百万group sample/s | PyTorch embedding・全更新ms |
| --- | ---: | ---: | ---: |
| 512 | 0.122 | 4.20 | 0.127 |
| 1,024 | 0.139 | 7.35 | 0.157 |
| 4,096 | 0.255 | 16.05 | 0.289 |
| 8,192 | 0.389 | 21.04 | 0.468 |

batch 8192で約2,100万group sample/sとなった。
専用FTは有効だが、PyTorch embeddingもcompile＋Graphで十分高速に動く。
全更新ではoptimizer等も含むため、FT単体ほど大きな差にはならない。

これは局所BC headのthroughput。全16グループの比較、critic、PPO損失、sampling等を含む
既存PPO学習のsamples/sではない。仮に1状態につき16グループの全forwardが必要なら、
8192 group rowsは512状態分に相当する。

## 検証と、速度以外に残る設計

- CPU cacheを512個の異なる状態で全再計算と照合し、action/scoreが完全一致。
- GPUの差分accumulatorは全再計算と整数で完全一致。
- GPUの融合kernel・packet経路のactionを全再計算と照合し、全測定batchで不一致0件。
- 専用FT backwardのEmbedding勾配をPyTorch参照実装と512/1024/4096/8192で照合。
- 学習用Graphのlossが有限であることを確認。
- CPU多threadの出力checksumは、同じbatchの1 thread結果と一致。
- Pythonのruff/format/pyright、C++の `-Wall -Wextra -Werror` を実行。

速度試作の特徴設計を、そのまま学習用に確定したわけではない。
現在のEmbeddingは模様の隣接関係を表すが、出力が指すlocal紙IDと模様の対応を明示する特徴も必要。
これは紙設計ごとに固定の12個のID–模様Embedding等で追加でき、moveごとの差分数は増やさずに済む。
ただし、その特徴を追加したモデルの速度・精度は今回測定していない。

加えて、今回のgreedy cacheはbest score/actionのみを保持する。
PPOの確率的rolloutにはlogits/logsumexpのcache、毎判断のsampling/logprob計算、criticが必要。
その追加コストを含むrolloutは未実装・未測定。

次に実装するなら、紙ID対応を含む特徴とCPU/GPUの量子化contractを確定し、
局所BCで精度を比較してから、CPU exportとRustのcompact observationに進むのが妥当。
速度の実現可能性は確認できたが、強さと提出プログラム全体の速度はこれから確認する。

## 外部実装の調査

- [Stockfish NNUE公式解説](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html#optimizing-the-trainer-cuda):
  疎FTのforward/backward専用CUDA kernelとPyTorch autogradの接続を解説する。
  gradientのatomic add、ゼロ勾配の扱いなどが参考になる。
- [Bullet](https://github.com/jw1912/bullet):
  NNUE型のネットワーク学習に使われる専用MLライブラリで、CUDA/ROCm/Metal学習をサポートする。
- [tatara](https://github.com/SH11235/tatara):
  Rustの将棋NNUE trainer。手で融合したCUDA kernelを使い、FP16/TF32等も比較する。
  [native benchmark仕様](https://github.com/SH11235/tatara/blob/main/docs/native-cuda-benchmark.md)は
  cold setupとGPU throughputを分け、標準batch 16,384で測る設計になっている。
- [Zenith](https://github.com/reckless-technology/zenith):
  maintainerのREADMEはClaude Codeによる監督下の実装を明記する。
  PyTorch/CUDA学習→量子化NNUE→CPU engineのpipelineと、量子化の一致検証を備える。
  本調査ではこれら外部trainerの速度や棋力を再測定していない。

GPU NNUE学習は最近初めて可能になったものではなく、既存の実用経路がある。
AI支援も使える現在、AHC074向けに小さな専用kernelを検証しながら作ることは現実的だった。

## 再現

repository rootから、GPUが見える環境で実行する。依存は既存uv環境のtorch/tritonのみ。
今回のGPU実行にはsandbox外のGPUアクセスを使った。

```bash
# CPU（native、同期/独立、1/6/12 thread）
g++ -O3 -march=native -ffast-math -std=c++20 -fopenmp -Wall -Wextra -Werror \
  contests/ahc-074/experiments/benchmark_nnue_scaling.cpp -o /tmp/ahc074-nnue-scaling
OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_PLACES=cores \
  /tmp/ahc074-nnue-scaling contests/ahc-074/artifacts/teacher_smoke.bin \
  /tmp/cpu-nnue.jsonl 1 150 512 1024 4096 8192

# AtCoder CPUの命令セットを断定しないため、AVX2と汎用buildも測定
# 上記の -march=native を -march=x86-64-v3、または
# -march=x86-64 -mtune=generic に置き換えてbatch=1を実行

# GPU inference・packet・学習（すべてのassertを含む）
uv run python3 contests/ahc-074/experiments/benchmark_nnue_gpu.py \
  --batches 1 150 512 1024 4096 8192 \
  --output-dir contests/ahc-074/artifacts/nnue_scaling/reproduce

# 同じ重みでsparse FT vs dense GEMM
uv run python3 contests/ahc-074/experiments/benchmark_nnue_dense.py \
  --output-dir contests/ahc-074/artifacts/nnue_scaling/dense_reproduce

```

今回の `UV_CACHE_DIR=/tmp/ahcrl-uv-cache`、
`TORCHINDUCTOR_CACHE_DIR=/tmp/ahc074-nnue-scaling-inductor`。
CPU flags等の全条件は本ページと実験ソースに記載した。

生データは `artifacts/nnue_scaling/` 以下:

- `summary.json`: 今回の集約結果。
- `cpu_native.jsonl`, `cpu_8192.jsonl`, `cpu_avx2.jsonl`, `cpu_portable.jsonl`。
- `gpu_packed/gpu.json`: 推論と転送。
- `training_final/gpu.json`: weight decay=0の学習。
- `ordinary_gpu/latency.json`: 現行policy。
- `dense/dense_comparison.json`: 同じ重みのdense/sparse比較。
