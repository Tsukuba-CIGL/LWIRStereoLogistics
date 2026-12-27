# LWIR Stereo in Logistics：コード

[English](README.md) | 日本語

WACV 2027 の論文

> **LWIR Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through**
> Kanoto Ishikawa, Shiori Kuno, Kazuma Kitazawa, Ayaka Hanyu, Hiroki Soda, Tsuyoshi Takatani
> 筑波大学 / 株式会社豊田自動織機

の推論・評価コードです。パッシブな長波長赤外（LWIR）ステレオ画像に小さな前処理をかけ、
学習済みのまま固定した可視ステレオの基盤モデル FoundationStereo で深度を推定し、
構造化光スキャナ（Zivid）の真値と比べます。

- `scripts/run_demo.py`：1シーンを前処理して FoundationStereo で推論する
- `scripts/eval.py`：推論結果を真値と比べ、RMSE・MAE などを出す
- `demo/`：すぐに試せるサンプル1シーン（1.8 MB）
- データセット（LWIRStereoLogistics、全49シーン）は別に配布しています（[README.md の Links](README.md#links) を参照）。
  - 論文の評価の中心は、マーカーなしの37シーン（単品：床 14・コンテナ 14、山積み 9）です。
  - 残りの12シーンはマーカーあり（床 6・コンテナ 6）で、マーカーの効果の比較（Sec. 5.5、Fig. 7、補足資料 S2.4）に使っています。

## 目次

1. [動作環境](#動作環境)
2. [セットアップ](#セットアップ)
3. [デモを動かす](#デモを動かす)
4. [前処理の設定](#前処理の設定)
5. [データセットで動かす](#データセットで動かす)
6. [評価](#評価)
7. [論文の数値の再現](#論文の数値の再現)
8. [真値とマスクの作り直し](#真値とマスクの作り直し)
9. [フォルダ構成](#フォルダ構成)
10. [ライセンス](#ライセンス) · [引用](#引用)

## 動作環境

- Linux、CUDA が使える NVIDIA GPU
- Python 3.11（3.10 でも動作を確認しています）
- 動作確認：Ubuntu 22.04、NVIDIA RTX PRO 4000 Blackwell（24 GB）、ドライバ 570、CUDA 12.8、torch 2.10.0

## セットアップ

### 1. clone

FoundationStereo は git の submodule として含めているので、`--recursive` を付けて clone します。

```bash
git clone --recursive https://github.com/Tsukuba-CIGL/LWIRStereoLogistics.git
cd LWIRStereoLogistics
```

`--recursive` を付けずに clone した場合は、あとから submodule を取得します。

```bash
git submodule update --init
```

### 2. Python 環境

FoundationStereo と本コードは同じ環境で動きます。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` のバージョンは、論文の深度マップをビット単位で再現できることを確認したものです。
Blackwell 世代の GPU には torch 2.7 以上が必要です。他の GPU や CUDA のバージョンでも動きますが、
数値がごくわずかに変わることがあります。

FoundationStereo を動かす環境をすでに持っている場合は、その環境をそのまま使えます。本コードが追加で使うのは
numpy、opencv、pyyaml、pillow だけです。FoundationStereo 用の既存の環境（Python 3.10、torch 2.4.1、RTX 4090）でも
デモが動くことを確認しています。このとき、評価値の差は 0.04 mm 以下でした。

### 3. FoundationStereo

FoundationStereo は再配布していません。submodule の `FoundationStereo/` は、本家（NVlabs）のリポジトリの
論文で使った commit（`bcd07f9`）を参照しているだけです。本家ではこの後の commit で推論に関わる処理が
変わっているため、commit を固定しています。

FoundationStereo を別の場所にすでに clone している場合は、環境変数 `LWIR_FS_DIR` でその場所を指定すれば、
そちらを使えます。このとき、下のスクリプトはその commit を表示するだけで、clone の状態は変えません。

### 4. 学習済みの重み

重みは自動ではダウンロードしません。`FoundationStereo/readme.md` の「Model Weights」にあるリンクから
フォルダ `23-51-11` を取得し、次の場所に置いてください。

```
FoundationStereo/pretrained_models/23-51-11/
├─ cfg.yaml
└─ model_best_bp2.pth
```

置いたら、次のスクリプトで確認します。論文と同じ重みであれば `ok` と表示されます。

```bash
bash setup_foundationstereo.sh
```

初回の推論では、FoundationStereo が `torch.hub` で DINOv2 のコードを取得するため、インターネット接続が必要です。

## デモを動かす

同梱のサンプル（床置き・マーカーなしの `transp`）を、論文の提案構成（full）で推論して評価します。

```bash
python scripts/run_demo.py --scene demo/session1/floor_nomark/transp --out outputs/demo
```

```bash
python scripts/eval.py --pred outputs/demo
```

次のように表示されれば、論文と同じ結果が得られています（論文 Tab. 1：15.1 / 9.9 mm）。

```
                        this run       paper
RMSE [mm]                 15.091      15.091
MAE [mm]                   9.905       9.905
median signed [mm]         2.790       2.790
> 20 mm behind [%]         6.505
pixels                     35988       35988
```

`run_demo.py` は `--out` のフォルダに次のファイルを書きます（省略時は `outputs/<構成名>/<配置>/<品目>/`）。

| ファイル | 内容 |
|---|---|
| `left_8bit.png`、`right_8bit.png` | 前処理後の、モデルに入力した画像 |
| `disp.npy` | 視差 [px]。右画像と重ならない画素は inf |
| `depth_meter.npy` | 深度 [m]。LWIR 左カメラの画像座標（平行化の有無は設定どおり） |
| `vis.png` | 左画像と視差の可視化 |
| `run.yaml` | シーン、設定、使ったフレーム、ソフトウェアのバージョン（`eval.py` が読む） |

## 前処理の設定

前処理は yaml ファイルで指定します（`--config`、省略時は `configs/full.yaml`）。

| ファイル | 内容 |
|---|---|
| `configs/full.yaml` | 論文の提案構成（full）。時間平均・縞ノイズ除去・平行化・2倍アップサンプリング・linear min-max。Tab. 1・2・4・5 などの主な結果はこの構成 |
| `configs/minimal.yaml` | Tab. 3 の最小構成（1フレーム、デノイズなし、アップサンプリングなし、linear min-max） |

```yaml
denoise: denoise_stripe_thresh   # denoise_stripe_thresh | no_denoise
tonemap: linear_minmax           # linear_minmax | linear_1-99 | gamma20 | sigmoid | equalize |
                                 # equalize_gamma05 | fieldscale_orig | fieldscale_clahe
mean: true                       # 各視点の全フレームを平均する。false は1フレームだけ使う
rectify: true                    # 平行化
scale: 2.0                       # アップサンプリング倍率（1.0 はなし）
```

処理の順番は「時間平均 → 縞ノイズ除去 → アップサンプリング → 平行化 → トーンマップ」です。
値の名前はデータセットの `results/evaluation_*.csv` と同じで、2 × 8 × 2 × 2 × 2 = 128 通りの
どの構成にも論文の評価値があります。

**平均なしのフレーム（`--frame`）。** `mean: false` のときは各視点1フレームだけを使います。

- `--frame release`（既定）：左右の両方にある、いちばん早い時刻のフレーム（同期したペア）
- `--frame paper`：論文の数値で使ったフレーム（session 1 のみ）

論文で使用した単一フレームによる結果を再現する場合は、`--frame paper` を指定してください。
公開版の既定値では、左右で共通する最も早いタイムスタンプのフレームを使用します。

```bash
python scripts/run_demo.py --scene demo/session1/floor_nomark/transp --config configs/minimal.yaml --frame paper --out outputs/demo_minimal
```

## データセットで動かす

データセットを `data/LWIRStereoLogistics/` に置きます（シンボリックリンクでも構いません）。
`--scene` にシーンのフォルダを指定すれば、デモと同じように動きます。

```bash
python scripts/run_demo.py --scene data/LWIRStereoLogistics/session2/piles/mix-rand --out outputs/mix-rand
```

```bash
python scripts/eval.py --pred outputs/mix-rand
```

複数のシーンや構成をまとめて実行するスクリプトは含めていません。`run_demo.py` をループで呼ぶか、
`lwirstereo` パッケージ（`prepare()`、`FoundationStereoRunner`、`metrics.evaluate()`）を使って書いてください。
モデルの読み込みを1回にしたい場合は後者が速くなります。

## 評価

`eval.py` は `run.yaml` から構成を読み、対応する真値とマスクを選んで、次の指標を mm で出します。

- RMSE、MAE
- 符号付き誤差の中央値（推論 − 真値。正なら真の表面より奥）
- 真の表面より 20 mm 以上奥にある画素の割合

結果は `metrics.yaml` にも保存されます。データセットの `results/` に同じシーン・構成の行があれば、論文の値を並べて表示します。

評価する範囲はデータセットの README（Evaluation protocol）と同じです。

| | session 1 | session 2（山積み） |
|---|---|---|
| 範囲 | ROI (80, 270, 40, 170)×倍率 ∩ マスク ∩ 推論 > 0 ∩ 真値 > 0 | マスク ∩ 推論 > 100 mm ∩ 真値 > 100 mm |
| 真値の前処理 | なし | 1画素の穴を 3×3 近傍の平均で埋める（2回） |
| 最小画素数 | 50（未満は報告しない） | — |

`--region roi`（ROI のみ）と `--region fullframe`（画像全体）も選べます（session 1 のみ）。

可視ステレオの推論・評価スクリプトは含めていません。可視リグの真値・マスク・評価値はデータセットに入っています。

## 論文の数値の再現

- 論文の深度マップは、上記の環境（torch 2.10.0+cu128、numpy 2.4.2、OpenCV 4.13）でビット単位で再現できます。
- 論文の表の元になったシーンごとの値は、データセットの `results/` にあります。
  `eval.py` はこれと照らし合わせて表示します。
- 比較手法（SGBM、ACVNet）のコードと結果は含めていません。

## 真値とマスクの作り直し

データセットの真値とマスクは計算済みのものを配布していますが、Zivid の深度と較正から作り直せます。
作り直した結果は、配布しているファイルと完全に一致します。

```bash
python tools/make_gt.py --dataset data/LWIRStereoLogistics --out rebuilt
```

```bash
python tools/make_masks.py --dataset data/LWIRStereoLogistics --out rebuilt
```

- `make_gt.py`：全シーンの `gt/`（`--scene` で個別に指定可）
- `make_masks.py`：session 1 のマスク。支持平面は配布している `planes*.yaml` を使います。
  `--refit-planes` でデータセットのシーンからフィットし直せますが、floor_nomark は論文の平面が
  データセットにない撮影も含めてフィットされているため、わずかに変わります。
- session 2 のマスクは評価結果から復元したもので、作り直しはできません。

## フォルダ構成

```
├─ setup_foundationstereo.sh   FoundationStereo と重みの確認
├─ requirements.txt
├─ configs/                    前処理の設定
├─ scripts/                    run_demo.py、eval.py
├─ lwirstereo/                 前処理・推論・評価のパッケージ
│   ├─ dataset.py              シーンフォルダの読み込み
│   ├─ frontend.py             前処理（denoiser.py、tonemapper.py、rectifier.py、fieldscale.py）
│   ├─ fs_runner.py            FoundationStereo の推論
│   └─ metrics.py              評価
├─ tools/                      真値・マスクの作り直し
├─ demo/                       サンプル1シーン
├─ LICENSE                     本コードのライセンス
├─ README.md、README.ja.md     英語版・日本語版の README
├─ licenses/                   同梱した第三者コードのライセンス
├─ data/                       データセットの置き場所
└─ FoundationStereo/           git submodule（本家の FoundationStereo の bcd07f9）
```

## ライセンス

### 本コード

本コードは独自ライセンスで公開しています。正式な条件は [`LICENSE`](LICENSE)（英語）のとおりで、以下はその要約です。

Copyright (c) 2026 University of Tsukuba and Toyota Industries Corporation.

**できること**

- 研究・教育目的での利用と改変（大学・研究機関での研究や教育、企業の社内での研究開発・評価）
- 本コードやその出力（深度マップなど）を使った研究成果の、論文・学位論文・発表での公表
- 自組織の中での共有
- GitHub 上での fork（改変版を公開しない場合に限ります）

**できないこと**

- 商用利用（製品・サービスへの組み込み、第三者へのサービスの提供、販売、受託業務での利用など）
- 第三者への再配布（改変版を含みます。他のサイトやリポジトリへの公開、他のソフトウェアへの同梱を含みます）
- 出力の、研究・教育目的以外での利用

**そのほかの条件**

- 研究成果を公表する場合は、論文を引用してください（[引用](#引用)）。
- 特許権・商標権などの許諾は含みません。
- 無保証です。第三者の知的財産権を侵害しないことも保証しません。権利者は、利用によって生じた損害について責任を負いません。
- 条件に違反した場合、ライセンスは自動的に終了し、利用の停止と複製の削除が必要です。
- 権利者は、予告なく配布を中止することがあります。
- 日本法に準拠し、紛争は日本商事仲裁協会の規則による東京での仲裁（日本語）で解決します。

商用利用の問い合わせ：Shiori Kuno（株式会社豊田自動織機、shiori.kuno@mail.toyota-shokki.co.jp）

### サンプルとデータセット

`demo/` はデータセットの一部のため、本コードのライセンスではなく、データセットと同じ
LWIRStereoLogistics Dataset License（[`demo/LICENSE.txt`](demo/LICENSE.txt)）で公開しています。
データセットの利用条件の要約は、データセットの README を参照してください。

### 第三者のコード

- FoundationStereo（本家のリポジトリを参照する git submodule、再配布なし）：NVIDIA の独自ライセンス。非商用の研究・評価目的に限ります。
  重みも同じライセンスです。詳しくは `FoundationStereo/LICENSE` を参照してください。
  本コードで FoundationStereo を使う推論には、本コードのライセンスと FoundationStereo のライセンスの両方が適用されます。
- `lwirstereo/fieldscale.py`：[Fieldscale](https://github.com/HyeonJaeGil/fieldscale)（commit `01e8750`）から
  変更せずに同梱しています。MIT License（`licenses/fieldscale_MIT.txt`）。
- DINOv2（FoundationStereo が実行時に取得）：Apache License 2.0。

## 引用

```bibtex
@inproceedings{ishikawa2027lwirstereo,
  title     = {{LWIR} Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through},
  author    = {Ishikawa, Kanoto and Kuno, Shiori and Kitazawa, Kazuma and Hanyu, Ayaka and Soda, Hiroki and Takatani, Tsuyoshi},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

Fieldscale を使った構成（`fieldscale_orig`、`fieldscale_clahe`）を利用する場合は、Fieldscale の論文も引用してください。
