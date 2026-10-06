# torch.compile と低精度 max pooling の備忘録

2026-10-06、AHC072 v15 の BF16 PPO で再現。PyTorch 2.12.1+cu130 / CUDA 13.0。
他コンテストでも、学習経路の `amax` を使うときに確認する。

## 原因

`torch.amax` は最大値に等しい要素へ勾配を等分する。単一の `argmax` を保存する方式ではない。

```text
is_max = (x == maximum)
dx = upstream_gradient / sum(is_max) * is_max
```

eager の BF16 計算では、直前の演算結果も最大値も同じ精度へ丸められる。
Inductor は融合した演算の途中の丸めを省略することがある。
今回、最大値を BF16 へ保存した一方、`is_max` の判定では直前の residual の加算を
FP32 で再計算し、BF16 への丸めを省略していた。
丸めた最大値に一致する要素が一つもなくなると、一致数が0となり、backward が0除算で NaN を返す。

生成された Triton コードでも、BF16 の最大値を FP32 へ読み戻した値と、
FP32 の `0.5 * branch_a + 0.5 * branch_b` を直接比較していることを確認した。
BF16 へ丸める演算は比較の手前に存在しなかった。

forward が有限でも、正常な backward を保証しない。
Encoder と pooling を別々に compile すると再現しない場合がある。
両方を一緒に compile し、融合が起きる状態で検証する。

## 対策

**max 集約を FP32 で行い、集約後に必要な dtype へ戻す。**

```python
maximum = (
    features.float()
    .masked_fill(~valid, torch.finfo(torch.float32).min)
    .amax(dim=reduce_dim)
    .to(features.dtype)
)
```

`valid` は features に broadcast できる形で渡す。
すべて無効になる系列は、集約後に `torch.where(valid.any(...), maximum, 0)` 等で処理する。
無効箇所に有限の最小値を使うことで、空系列の計算でも `-inf` を後続へ渡さない。

`features.amax(...).float()` では遅い。最大値と一致判定の精度を合わせるには、
**amax の前に** FP32 にする必要がある。
`.clone()` や `.contiguous()` を計算境界として頼らない。融合によって境界がなくなる可能性がある。
一致数を `clamp_min(1)` にするだけでは、誤った比較を直せず、本来の勾配を失う。
`max(dim=...).values` への置き換えは同点への勾配配分を変えるので、同じ対策として扱わない。

BF16 入力をそのまま FP32 へ変換する eager 計算では値自体は変わらず、集約後に戻せば最大値も同じ。
compiled 計算では融合時の丸め方により、小さな数値差が残る場合がある。
checkpoint の parameter 形状には影響しない。

## 今回の修正箇所と検証

- `src/ahcrl/contests/ahc072/model.py`: critic の盤面 max 集約と系列Encoderの max 集約。
- `tests/ahcrl/contests/test_ahc072_model.py`: `test_compiled_bf16_critic_has_finite_gradients`。
  CUDA / Inductor / fullgraph の実経路で、空塔と壁を含む入力の forward・backward を確認する。
- v15 BC checkpoint を読み込んだ actor/critic 全体でも、修正前の非有限勾配と修正後の有限勾配を確認。

調査時は `TORCH_COMPILE_DEBUG=1` で生成された `fx_graph_readable.py` と
`output_code.py` を見る。最大値の保存 dtype、一致比較の再計算 dtype、
backward の一致数による除算を追う。
CPU eager や `backend="eager"` の compile だけでは、Inductor の融合に起因する問題を検出できない。

FP16 でも同じ構造に注意する。ただし今回の再現・修正確認は BF16 で実施した。

## 他コンテストの AdaptivePool

`src/ahcrl/contests/ahc061/model.py` の `ValueNetwork` は
`AdaptiveAvgPool2d(1)` と `AdaptiveMaxPool2d(1)` を使っている。
max 側は最大位置の index に勾配を返すため、`amax` の一致数による等分配とは異なる。
今回の「一致数が0になる」経路を避けられる構成なので、理由とこの備忘録への参照をコードにも記した。
同点への勾配の扱いも変わるため、単純な短縮として `amax` へ置き換えない。
avg 側は今回の問題の回避策ではない。

AHC063 の critic にも `amax` が残っている。今回、挙動の変更はしていない。
BF16 / compile の学習を変更する際は、同じ観点で backward を検証する。
