> 履歴: この文書は廃止した4窓教師の測定記録。現在の教師と実行方法は [SUPERVISED.md](../SUPERVISED.md) を参照。

# 教師の操作数改善（2026-10-31）

## 結果

開発用seed 0–3で探索方法を比較した後、未使用のseed 1000000–1000019で
全1024注文を評価。各ケースの操作列は公式parser/scorerで検証した。
スコアは`384*誤注文数+操作数`。全条件で誤注文0のため、表の平均スコアは総操作数と一致する。

| 紙の設計 | 教師 | 操作/注文 | 平均スコア | 旧教師比の削減 | 平均秒/ケース | 最大秒 |
|---|---|---:|---:|---:|---:|---:|
| frequent_four | subset_bfs（旧） | 51.088 | 52,313.9 | — | 0.097 | 0.103 |
| frequent_four | insertion_fast | 31.838 | 32,601.8 | 37.68% | 0.242 | 0.245 |
| frequent_four | insertion（新既定） | 30.916 | 31,658.2 | 39.48% | 0.735 | 0.771 |
| cover_four | insertion | **30.698** | **31,434.9** | **39.91%** | **0.711** | **0.726** |

時間は同じローカルマシンでreleaseビルドを逐次実行した値。
公式入力生成・環境初期化・計画・環境stepを含み、最後の公式parser/scorerによる再検証を除く。
AtCoder実行環境の時間ではない。各1024注文を通した計測であり、1注文の値ではない。
公式の対話testerでもseed 0–2を確認し、壁時計時間0.707 / 0.699 / 0.678秒で正常終了。
スコアは31,688 / 31,606 / 31,011で非対話評価と一致した。

生データ・各seedの入出力は`artifacts/teacher_search/`、集計はその`summary.json`。
生成物はgit対象外。

## 改善した点

旧教師は、目標とどこかが異なる紙をグループの最奥へ送る操作だけを探索していた。
この操作でブロック紙を深く埋めるため、次の注文でも再利用しにくい。
新教師は全12深さを調べ、目標と合う紙を手前へ出す操作も選べる。
1操作後の完了手数は16状態のDPで計算し、完了手数が減る操作を選ぶ。
さらに全合法2操作での完成も調べ、同じ手数では将来コストの近似値を使って並びを選ぶ。
最大128操作と必ず注文を完成させる性質を維持する。

紙の設計も比較した。4枚のブロック紙を単に頻出上位にする代わりに、
16パターンから4枚を選ぶ全1820組を調べ、商品一覧からの頻度付き最小Hamming距離を
最小化する`cover_four`を追加した。速度を保ちつつ追加で小さく改善した。
2窓ごとの紙・部分的な窓だけ覆う追加紙も試作したが、この探索との組合せでは
既存形式を超える改善を確認できず、最終実装には採用していない。

## 再現

```bash
python3 contests/ahc-074/experiments/benchmark_teacher.py --num-seeds 20
```

4条件を同じseedで比較し、公式採点・誤注文0を確認する。
教師だけを評価する場合:

```bash
cargo run --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml \
  --bin evaluate_teacher -- --seed-start 1000000 --num-seeds 20 \
  --paper-design cover_four --teacher insertion \
  --output-dir contests/ahc-074/artifacts/eval/teacher_cover_insertion
```

対話実行:

```bash
cargo build --release --manifest-path contests/ahc-074/rl-tools/Cargo.toml --bins
cargo build --release --manifest-path contests/ahc-074/tools/Cargo.toml --bin tester
contests/ahc-074/tools/target/release/tester \
  contests/ahc-074/rl-tools/target/release/teacher cover_four insertion \
  < contests/ahc-074/tools/in/0000.txt > /tmp/ahc074-cover.out
```

教師データ生成・BCは[SUPERVISED.md](../SUPERVISED.md)を参照。
既存の`frequent_four`用学習設定を使う場合も、再生成するデータの教師は既定で新教師になる。
`cover_four`を選んだデータではBC・PPOの両方で`--paper-design cover_four`を指定する。

## BC + PPOで改善する余地

- 2手を超える準備操作を含めた最短解探索は行っていない。1操作＋DPは上界を使うヒューリスティック。
- 同じ現在手数の候補に使う将来価値は、16目標を一様とした貪欲除去コストの近似。
  商品一覧の偏りや、複数注文先の期待累積操作数を厳密には最適化していない。
- 将来のために現在1操作余分に使う選択は、現在手数を優先する教師では選ばれにくい。
  PPOはgamma=1の実スコア報酬により、そのような並びの改善も学習対象にできる。
- 紙の選択に用いるHamming距離は実際の並べ替えコストの代理目的。
  紙の設計を学習で変える実装は今回追加していない。

NNUE・合法行動mask・BCデータのshapeは共通で、教師の行動範囲はPPOでも全て選べる。
BCで教師の操作を学んでから、同じ紙設計のPPOへ重みを渡せる。
PPOが教師を超えること自体は未検証であり、実際の改善幅は学習実験で確認する必要がある。

## 検証

- `make contest-check CONTEST=ahc-074`: format・Clippy・Rustテスト7件成功。
- Ruff lint/format・Pyright成功。
- AHC074のPython関連テスト: 18件成功、CUDAテスト1件はGPU非利用環境のためskip。
- `cover_four`データの教師スナップショット200操作を学習環境で再生し、観測と行動を照合。
- 新教師でseed 0–3の125,807サンプルを生成し、BCの2 minibatch学習・checkpoint保存、
  その重みでPPOの256 step・8 optimizer step・全注文のsmoke評価・保存を実行した。
  結果は`artifacts/teacher_search/pipeline/smoke.json`。これは接続確認であり、
  少量学習・操作上限を短くしたsmokeなので学習モデルの強さを評価する結果ではない。
