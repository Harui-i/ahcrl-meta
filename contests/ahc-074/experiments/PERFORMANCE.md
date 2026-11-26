# AHC074 推論速度の調査（2026-10-31）

> 過去の速度調査。現在のPPO・BCは[本番NNUE](../README.md#モデル)へ移行済み。
> 以下の「現行／既存モデル」は調査当時の旧MLPを指す。本番NNUEは31特徴・FP32で、
> この量子化試作とは特徴・重み・実装が異なる。以下のµs/throughputを本番へ直接適用できない。
> 旧MLPと専用ベンチマークは削除したため、旧MLPの再測定コマンドは利用できない。

## 結論

現時点では、最初に既存モデルの推論経路をcompileする方が確実。
同じ学習済み重みの150seed評価を **190.32秒 → 84.92秒** に短縮できた。
150seedすべての最終スコアは完全一致した。
NNUE型の局所モデルもCPUで高速に動くが、こちらは未学習の計算速度試作で、
模倣精度や実スコアの維持はまだ確認していない。

本調査では本番のmodel/evaluate/train実装は変更せず、実験スクリプトのみ追加した。

## 測定条件

- GPU: NVIDIA GeForce RTX 5070 Ti。
- CPU: AMD Ryzen 5 8600G、PyTorch/nativeベンチマークともCPU 1 thread。
- PyTorch 2.12.1+cu130。既存モデルはFP32、TF32精度設定は変更しない。
- checkpoint: `artifacts/ppo/run_20261030_230505/checkpoint_latest.pt`。
- 学習進捗: 20,447,232 environment steps / 39 updates。
- policyは5,994パラメータ。criticは評価しない。
- Microbenchmark入力は既存教師データの実観測。各条件をwarmupし、反復測定3区間の中央値を採用。
- GPU/eagerは各60反復、CPU/compileの比較は各10反復。
- MicrobenchmarkのpipelineはCPU観測のtensor化、GPUへの転送、actionのCPU取得を含む。
  Rust環境遷移、IPC、NumPyのactive行抽出は含まない。
- GPU resident測定は観測をGPUに置き、反復後に同期する。これはpipelineのレイテンシと異なる。
- 複数のベンチマーク区間で1〜2割程度の変動がある。単発の評価時間と反復平均を混同しない。

## 同じモデルの比較

単位はms/呼び出し。150並列は150ケース分をまとめた時間であり、1ケースの時間ではない。

| 処理 | batch=1 | batch=150 |
| --- | ---: | ---: |
| 現在のsample(temperature=0)、CPU | 1.214 | 123.458 |
| 同じCPUモデル、greedy専用＋compile | 0.302 | 52.493 |
| 現在のsample(temperature=0)、GPU | 1.811 | 2.242 |
| greedy専用、GPU eager | 1.424 | 1.782 |
| greedy専用、GPUの手動CUDA Graph | 0.398 | 1.459 |
| greedy専用、GPU compile(reduce-overhead) | **0.200** | **0.498** |

compile GPUのresident処理だけなら、batch=1で0.067ms、batch=150で0.159ms。
実際には観測のtensor化・転送・同期があるため、0.159msだけをeval時間へ掛けてはいけない。

`Greedy` は元policyのcontext/conditionalをそのまま使用し、Categorical生成・sampling用の
正規化・logprob計算を除去する。選択は元と同じ二段階argmax。
`torch.compile(fullgraph=True, dynamic=False, mode="reduce-overhead")` で全体をcompileした。
手動CUDA Graphはcompileなしの比較用であり、両方を二重に掛けた値ではない。

PyTorch公式の `reduce-overhead` は、小さなbatchなどに対しCUDA GraphでPython等の
overheadを減らすモードとして説明されている。
[torch.compile公式ドキュメント](https://docs.pytorch.org/docs/stable/generated/torch.compile)

今回の入力では、eager/専用greedy/手動Graphのaction一致をassertした。
compiledモデルもbatch=1/150の測定入力でaction不一致0件。
これは学習済み重みの変換であり、新しいアーキテクチャの学習は不要。

初回compileは別途必要。MicrobenchmarkではGPUで約4〜6秒、CPUで約3〜15秒。
後述のfull evalは既存Inductorディスクcacheを使って初回warmup約1.16秒だった。
本番で初めて使うときの初回コストは環境・cache状態に依存する。

### 特徴計算とNN本体

GPU batch=150、eager、観測GPU常駐での切り分け:

- 非学習の特徴計算（paper_features + move_features、選択紙を固定）: 約1.27ms。
- 特徴計算済みのMLP/readout部分: 約0.26ms。

各区間は独立測定なので、足し算して元の正確な時間になるものではない。
現行policy自体は小さいが、192枚×64窓の露出判定や192挿入候補の表示・集計に
多数のtensor操作を使い、同じvisibility計算にも重複がある。
CPUにそのまま移すと特徴計算が重い。MLPの層やパラメータだけを減らしても、
このコストは残る。compileは処理の融合とlaunch overheadの削減に効果があった。

## 実際の150seed評価

固定紙frequent_four、操作上限384、seed 1000000〜1000149、greedy。
Rust env_workers=0（自動選択）。同じcheckpointと同じevaluate関数を使う。

| 測定 | 現行 | compiled greedy |
| --- | ---: | ---: |
| eval全体 | 190.321秒 | **84.921秒** |
| 観測転送・policy推論等 | 138.029秒 | 43.194秒 |
| Rust step/IPC | 50.291秒 | 39.922秒 |
| 平均絶対スコア | 107,023.773333 | 107,023.773333 |
| 平均誤注文 | 144.02 | 144.02 |
| 平均操作 | 51,720.093333 | 51,720.093333 |

- 全150seedの個別スコアが完全一致。
- 実行中53回、合計7,844状態についてeagerのactionと照合し、不一致0件。
  全stateのaction列を照合したわけではない。
- 両方ともバッチ推論呼び出し52,604回、総環境行動選択7,779,617回。
- compiledの最終盤は150件未満になっても固定150行へpadし、batch変化での再compileを避ける。
- compiled全体84.921秒はcache済みcompile/warmupの1.164秒を含む。
- eagerに対して全体で約2.24倍高速。推論側の時間は約3.20倍高速。
- Rust側の時間も変動しているので、190→85の全差分がGPUのcompile効果そのものとは断定しない。

前回の「約3ms」は150ケースをまとめた1stepの壁時計時間で、
190.321 / 52,604 = 約3.62ms。そのうち推論側は約2.62msだった。
1ケース単独のNNレイテンシが3.62msという意味ではない。

compiled evalではRust step/IPCだけで約40秒残る。
したがってNNの計算だけをさらに速くしても、全体が同じ倍率で速くなるわけではない。
さらに詰めるなら、固定紙の再転送削減、観測/IPCの見直し、CPU native側への統合も対象になる。

## NNUE型のCPU試作

`benchmark_nnue.cpp` は速度の実現可能性を調べるための未学習モデル。
現行policyの重みを移植したものではない。教師の実軌跡2,048操作を入力として再生する。
予測actionは計算するが、次の状態へ進めるactionは教師の記録を使う。
150ケース測定は同じ軌跡を150状態に複製する。150異なるseedを解いた評価ではない。
IPC、公式環境遷移、Python、モデルの学習は測定に含めない。

設計:

1. 固定紙の16個の4窓グループを独立に表す。
2. 紙の模様は24種類（4窓の全面紙16種類＋単独紙8種類）。端点記号を加え25種類。
3. `(目標4bit, 隣接する紙模様, 次の紙模様)` をEmbedding indexにする。
4. 各グループは13個の有効な隣接edgeのEmbedding和を256次元accumulatorとして持つ。
5. 1枚の挿入で変わるedgeは高々6個なので、そのEmbeddingを加減算する。
6. 256→32→144の浅いheadで、12枚×12挿入位置のlocal actionを採点する。
   hidden紙はmaskし、グループ内argmaxと16グループのargmaxを取る。
7. 変更したグループ以外の15グループの出力は再利用する。
8. 注文変更でそのグループの目標が変わったら、そのaccumulatorと出力を再計算する。

Embeddingはint16、accumulatorはint32、headはFP32、入力にclipped ReLUを使う。
約257.7万パラメータのうち99.5%が入力側Embedding。
重みは固定seedの乱数であり、量子化した学習済みモデルの精度は未確認。
通常のPyTorch Embeddingを毎回呼ぶ速度ではなく、nativeの差分更新速度を測っている。

NNUEの「疎な入力・少ない入力変化・整数演算を活かす」という考え方は
[Stockfish公式NNUE解説](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html)を参照。
今回は絶対位置Embeddingではなく隣接関係を使う。
絶対位置では紙の挿入で多数の紙の位置が変わり、差分が疎にならないためである。

### CPU native測定

CPU 1 thread、`g++ -O3 -march=native -ffast-math -std=c++20`。
C++ループのSIMD化を許すためfast-mathを明示する。GPUのFP32既存policyと精度条件は異なる。
各3回、各2,048操作の中央値。初期accumulator構築も測定区間に含む。

| 試作の計算方法 | batch=1 | batch=150 |
| --- | ---: | ---: |
| 全16グループを毎回全再計算 | 17.48µs | 2.645ms |
| 出力cache、変更グループのaccumulatorは全再計算 | 1.55µs | 0.209ms |
| 出力cache＋Embedding差分更新 | **1.30µs** | **0.165ms** |

差分accumulatorは全2,048遷移について全再計算と整数で完全一致することを検証した。
cache方式と全再計算方式の予測結果のchecksumも一致した。

この試作では大きな改善は「15グループの出力まで再利用する」部分。
差分Embeddingだけの追加効果はbatch=150で0.209→0.165ms、約1.26倍。
入力側に大きなEmbeddingを置くだけで速くなるという結果ではない。

CPU nativeの計算速度には大きな余地があるが、同じスコアを出せることは未検証。
現行モデルからこちらへ移行するには、特徴・出力空間・学習・量子化・native exportの設計が必要。
既存教師のlocal actionを教師信号にできるため、まず小さな模倣学習比較が適している。

## 次の実装の優先順位

1. **現在のpolicyにcompiled greedy評価を導入する。**
   重みを維持して150seed評価の一致まで確認済み。まず約85秒を基準にする。
2. **環境/転送側の約40秒を切り分ける。**
   NN高速化だけではなく、固定紙の再転送やdense観測の再生成、IPCも考慮する。
3. **CPU向けの局所NNUEモデルを模倣学習で比較する。**
   強さを維持できれば、Rust/C++環境内でNNも実行し、毎手のGPU往復やdense観測を省ける。
   この統合によるfull eval時間はまだ測定していない。

## 再現コマンド

リポジトリrootから実行する。GPUが見える実行環境を使う。
出力はartifacts以下のJSON/JSONL。

```bash
g++ -O3 -march=native -ffast-math -std=c++20 -Wall -Wextra -Werror \
  contests/ahc-074/experiments/benchmark_nnue.cpp -o /tmp/ahc074-benchmark-nnue
/tmp/ahc074-benchmark-nnue contests/ahc-074/artifacts/teacher_smoke.bin
```

今回の実測では `UV_CACHE_DIR=/tmp/ahcrl-uv-cache` と
`TORCHINDUCTOR_CACHE_DIR=/tmp/ahc074-inference-inductor` を使用した。
CPU検証にも同じGPU可視環境を使用したが、CPUモデルのtensorはCPUに置いている。

生データ:

- `artifacts/inference_benchmark/eager/latency.json`
- `artifacts/inference_benchmark/compiled_gpu/latency.json`
- `artifacts/inference_benchmark/compiled_cpu/latency.json`
- `artifacts/inference_benchmark/full_compiled/evaluation.json`
- `artifacts/inference_benchmark/nnue_target_conditioned.log`

## 追加調査

CPU 1/6/12 thread、GPUのbatch 512〜8192、転送の差分化、GPU学習、
同じ重みでのdense/sparse比較は[NNUE scaling調査](NNUE_SCALING.md)を参照。
