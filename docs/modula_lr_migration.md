# Modulaのmass/sensitivity廃止に伴うlr移行

全コンテストのModulaは、層ごとのgeometryが返す単位更新方向を同じglobal lrで更新する。
mass/sensitivity、接続graph、履歴別配分、target norm overridesは廃止した。
凍結には`requires_grad=False`を使う。weight_decayはAdamWを含む全config/defaultで0。

## 算定方法

旧コードで各configとModula defaultのモデルをCPU・FP32で構築し、名前順のパラメータに
`torch.Generator().manual_seed(0)`から標準正規乱数を生成した。boundedパラメータには
その符号を参照方向として使う。旧履歴別配分も反映し、geometry変換後の方向の二乗和を記録した。
旧コードの配分なし設定は単位係数として扱う。bounded diagonalでは更新上限も反映する。

`new_lr = old_lr * sqrt(old_direction_energy / new_direction_energy)`で換算し、
8桁の有効数字でconfig/defaultへ直接設定した。更新RMSは方向の二乗和を全パラメータ数で
割った平方根にlrを掛けた値。参照値とcheckpointのキー・形状のハッシュは
[`modula_lr_migration.json`](../tests/ahcrl/nn/fixtures/modula_lr_migration.json)に保存し、
存続する構成について新実装で再検証する。AHC072はv15への統一時に旧構成の
回帰fixtureを削除した。以下の換算一覧は移行当時の記録であり、削除済み設定も含む。
学習時に旧係数を計算する処理はない。

比較するのは減衰・射影前の勾配更新であり、実勾配、各層の更新量、KL、学習性能の一致は保証しない。
projectionとweight decayの効果は換算に含めない。既存の配分なし比較2設定のlr=0.005は維持した。
AdamWのlrは変更していない。

## 換算一覧

| config / default | 旧lr | 新lr |
|---|---:|---:|
| `contests/ahc-061/configs/ppo_modula.toml` | 0.3 | 0.00088296365 |
| `contests/ahc-063/configs/ppo_modula.toml` | 0.3 | 0.00049260431 |
| `contests/ahc-072/configs/ppo_bc_a1_4096.toml` | 0.3 | 0.0002026452 |
| `contests/ahc-072/configs/ppo_bc_b0_4096.toml` | 0.3 | 0.00019193213 |
| `contests/ahc-072/configs/ppo_bc_c1_4096.toml` | 0.3 | 0.00019868518 |
| `contests/ahc-072/configs/ppo_bc_suffix_dot_4096.toml` | 0.3 | 0.00027225374 |
| `contests/ahc-072/configs/ppo_bc_suffix_dot_local_fusion_4096.toml` | 0.3 | 0.0002348563 |
| `contests/ahc-072/configs/ppo_bc_suffix_dot_local_fusion_no_mass_4096.toml` | 0.005 | 0.005 |
| `contests/ahc-072/configs/ppo_bc_w1_4096.toml` | 0.3 | 0.00018971784 |
| `contests/ahc-072/configs/ppo_bc_w2_4096.toml` | 0.3 | 0.00018856873 |
| `contests/ahc-072/configs/ppo_grid_attention_action_history_compare.toml` | 0.3 | 0.00031752215 |
| `contests/ahc-072/configs/ppo_grid_attention_history_1024.toml` | 0.3 | 0.00019193213 |
| `contests/ahc-072/configs/ppo_grid_attention_supervised_init.toml` | 0.3 | 0.00031752215 |
| `contests/ahc-072/configs/ppo_modula.toml` | 0.3 | 0.00019193213 |
| `contests/ahc-072/configs/ppo_modula_noewma.toml` | 0.5 | 0.00088473661 |
| `contests/ahc-072/configs/ppo_modula_noewma_ezcur.toml` | 0.5 | 0.00088473661 |
| `contests/ahc-072/configs/ppo_smoke.toml` | 0.0003 | 5.4550307e-07 |
| `contests/ahc-072/configs/ppo_transformer.toml` | 0.3 | 0.00044714023 |
| `ahc072.train_ppo.DEFAULT_CONFIG` | 0.0003 | 5.2644446e-07 |
| `contests/ahc-072/configs/supervised_bc_a1_4096.toml` | 0.5 | 0.00053944269 |
| `contests/ahc-072/configs/supervised_bc_b0_4096.toml` | 0.5 | 0.00054635079 |
| `contests/ahc-072/configs/supervised_bc_c1_4096.toml` | 0.5 | 0.00054200746 |
| `contests/ahc-072/configs/supervised_bc_suffix_dot_4096.toml` | 0.5 | 0.00069730782 |
| `contests/ahc-072/configs/supervised_bc_suffix_dot_local_fusion_4096.toml` | 0.5 | 0.00063613753 |
| `contests/ahc-072/configs/supervised_bc_suffix_dot_local_fusion_no_mass_4096.toml` | 0.005 | 0.005 |
| `contests/ahc-072/configs/supervised_bc_w1_4096.toml` | 0.5 | 0.00047595818 |
| `contests/ahc-072/configs/supervised_bc_w2_4096.toml` | 0.5 | 0.00042410412 |
| `contests/ahc-072/configs/supervised_grid_attention.toml` | 0.3 | 0.00067351774 |
| `contests/ahc-072/configs/supervised_grid_attention_history_1024.toml` | 0.5 | 0.00054635079 |
| `contests/ahc-072/configs/supervised_train.toml` | 0.4 | 0.002297986 |
| `contests/ahc-072/configs/supervised_transformer.toml` | 0.4 | 0.0018190583 |
| `ahc072.train_supervised.DEFAULT_CONFIG` | 0.3 | 0.0017234895 |
| `contests/c-league2026-2-open/configs/ppo_smoke.toml` | 0.3 | 0.0010254984 |
| `contests/c-league2026-2-open/configs/ppo_train.toml` | 0.3 | 0.0010254984 |
| `c_league2026_2_open.train_ppo.DEFAULT_CONFIG` | 0.3 | 0.0010254984 |
| `contests/c-league2026-2-open/configs/supervised_train.toml` | 0.3 | 0.0017157516 |
| `c_league2026_2_open.train_supervised.DEFAULT_CONFIG` | 0.3 | 0.0017157516 |

## checkpointとGumbel

配分廃止時にはモデルのパラメータ名・形状とforwardを維持した。AHC072は現在v15のみ対応する。
対応構成のBC/PPO checkpointは重みの初期値として
読み込める。旧配分runの完全resume移行は対象外で、Modula optimizer stateはv6へ更新した。
v5以前はモデル重みのみ読み込んで新しいoptimizerを使う。新形式runは通常どおりresumeできる。

Gumbelの初期checkpointからlr・weight_decayを引き継がない。
新規開始時はconfigの`lr`または`--lr`が必須。`gumbel_train.toml`には現在の
移行時の`ppo_modula.toml`に対応する`lr=0.00019193213`を明記した。checkpointの構成に合わせて
指定する。weight_decayの既定値は0。Gumbel resumeは新runに保存された設定を使う。

過去の実験記録と保存済みartifactは変更していない。CLIから非ゼロのweight_decayを指定する
optimizer機能は残しているが、通常の設定は0を使う。
