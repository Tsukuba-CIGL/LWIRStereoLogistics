# LWIR Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through

**WACV 2027 (Applications Track)**

Kanoto Ishikawa<sup>1</sup>, Shiori Kuno<sup>2</sup>, Kazuma Kitazawa<sup>1</sup>, Ayaka Hanyu<sup>2</sup>, Hiroki Soda<sup>2</sup>, Tsuyoshi Takatani<sup>1</sup>

<sup>1</sup>University of Tsukuba&emsp;<sup>2</sup>Toyota Industries Corporation

English | [日本語](README.ja.md)

## Abstract

Transparent, film-wrapped, and dark goods are common in logistics, yet they defeat both visible stereo and structured-light scanning, which depend on the surface reflectance these materials lack. We measure them in the long-wave infrared (LWIR), where an object is imaged by its own thermal emission and its visible-light behavior becomes irrelevant. As no stereo foundation model exists for thermal images, we keep a visible one frozen and close the domain gap with an LWIR front end of inter-camera sensitivity correction, stripe-noise removal, and tone mapping. Scoring depth on the object region alone, as a picking system does, we measure 14 photometrically challenging goods against calibrated ground truth to 18.1 mm RMSE at a 1.6 m working distance, over 37 scenes on the floor, inside a logistics container, and piled in it. Our central result is a material effect rather than an overall accuracy claim: the two modalities fail on disjoint materials. Visible stereo degrades on exactly the goods a scanner cannot measure without a matte coating, and places them *behind* their true surface, where a gripper trusting that depth closes beyond the object. Ours is unmoved by the material.

## Links

- Paper: coming soon
- Project page: coming soon
- Dataset: coming soon

## This repository

Inference and evaluation code for the paper. The code applies a small front end to passive
long-wave infrared (LWIR) stereo images, estimates depth with FoundationStereo, a visible stereo
foundation model kept frozen, and compares the result with the ground truth of a structured-light
scanner (Zivid).

- `scripts/run_demo.py`: preprocess one scene and run FoundationStereo on it
- `scripts/eval.py`: compare the estimate with the ground truth and report RMSE, MAE and more
- `demo/`: one sample scene to try right away (1.8 MB)
- The dataset (LWIRStereoLogistics, 49 scenes) is distributed separately (see [Links](#links)).
  - The paper's main evaluation uses the 37 scenes without markers (single goods: 14 floor and
    14 container; 9 piles).
  - The other 12 scenes have markers (6 floor and 6 container) and are used for the marker
    comparison (Sec. 5.5, Fig. 7, Supp. S2.4).

## Contents

1. [Requirements](#requirements)
2. [Setup](#setup)
3. [Running the demo](#running-the-demo)
4. [Front-end configuration](#front-end-configuration)
5. [Running on the dataset](#running-on-the-dataset)
6. [Evaluation](#evaluation)
7. [Reproducing the paper's numbers](#reproducing-the-papers-numbers)
8. [Rebuilding the ground truth and masks](#rebuilding-the-ground-truth-and-masks)
9. [Repository layout](#repository-layout)
10. [License](#license) · [Citation](#citation)

## Requirements

- Linux and an NVIDIA GPU with CUDA
- Python 3.11 (also tested with 3.10)
- Tested on Ubuntu 22.04, NVIDIA RTX PRO 4000 Blackwell (24 GB), driver 570, CUDA 12.8, torch 2.10.0

## Setup

### 1. Clone

FoundationStereo is included as a git submodule, so clone with `--recursive`.

```bash
git clone --recursive https://github.com/Tsukuba-CIGL/LWIRStereoLogistics.git
cd LWIRStereoLogistics
```

If you cloned without `--recursive`, fetch the submodule afterwards:

```bash
git submodule update --init
```

### 2. Python environment

FoundationStereo and this code run in the same environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` reproduce the paper's depth maps bit for bit. Blackwell GPUs
need torch 2.7 or later. Other GPUs and CUDA versions work too, but the numbers can change very
slightly.

If you already have an environment for FoundationStereo, you can use it as is. Beyond
FoundationStereo, this code only needs numpy, opencv, pyyaml and pillow. We confirmed that the demo
runs in an existing FoundationStereo environment (Python 3.10, torch 2.4.1, RTX 4090), with the
metrics within 0.04 mm of ours.

### 3. FoundationStereo

FoundationStereo is not redistributed here. The submodule `FoundationStereo/` only refers to the
upstream (NVlabs) repository, at the commit used for the paper (`bcd07f9`). The commit is pinned
because later upstream commits change the inference code.

If FoundationStereo is already cloned elsewhere, you can use it instead by pointing the
environment variable `LWIR_FS_DIR` to it. The setup script below then only reports its commit; it
does not change your checkout.

### 4. Pretrained weights

The weights are not downloaded automatically. Get the folder `23-51-11` from the link in the
"Model Weights" section of `FoundationStereo/readme.md` and put it here:

```
FoundationStereo/pretrained_models/23-51-11/
├─ cfg.yaml
└─ model_best_bp2.pth
```

Then check the setup. The script prints `ok` if the weights are the ones used for the paper.

```bash
bash setup_foundationstereo.sh
```

On the first run, FoundationStereo fetches the DINOv2 code through `torch.hub`, so an internet
connection is needed.

## Running the demo

Run the bundled sample (`transp`, on the floor without markers) with the paper's proposed
configuration (full) and evaluate it.

```bash
python scripts/run_demo.py --scene demo/session1/floor_nomark/transp --out outputs/demo
```

```bash
python scripts/eval.py --pred outputs/demo
```

The following output means that you get the paper's result (paper Tab. 1: 15.1 / 9.9 mm).

```
                        this run       paper
RMSE [mm]                 15.091      15.091
MAE [mm]                   9.905       9.905
median signed [mm]         2.790       2.790
> 20 mm behind [%]         6.505
pixels                     35988       35988
```

`run_demo.py` writes the following files to `--out` (default
`outputs/<config>/<placement>/<item>/`).

| File | Content |
|---|---|
| `left_8bit.png`, `right_8bit.png` | the preprocessed images given to the model |
| `disp.npy` | disparity [px]; inf where the right image has no overlap |
| `depth_meter.npy` | depth [m] in the LWIR left camera's image (rectified or not, as configured) |
| `vis.png` | left image and colour-coded disparity |
| `run.yaml` | scene, configuration, frames used and software versions (read by `eval.py`) |

## Front-end configuration

The front end is set in a yaml file (`--config`, default `configs/full.yaml`).

| File | Content |
|---|---|
| `configs/full.yaml` | the paper's proposed configuration (full): temporal averaging, stripe denoising, rectification, 2× upsampling, linear min-max. Used for the main results, such as Tab. 1, 2, 4 and 5 |
| `configs/minimal.yaml` | the minimal configuration of Tab. 3 (one frame, no denoising, no upsampling, linear min-max) |

```yaml
denoise: denoise_stripe_thresh   # denoise_stripe_thresh | no_denoise
tonemap: linear_minmax           # linear_minmax | linear_1-99 | gamma20 | sigmoid | equalize |
                                 # equalize_gamma05 | fieldscale_orig | fieldscale_clahe
mean: true                       # average all frames of each view; false uses one frame
rectify: true                    # rectification
scale: 2.0                       # upsampling factor (1.0 = none)
```

The stages run in this order: temporal averaging, stripe denoising, upsampling, rectification,
tone mapping. The value names match the dataset's `results/evaluation_*.csv`, which holds the
paper's numbers for every one of the 2 × 8 × 2 × 2 × 2 = 128 configurations.

**Frame without averaging (`--frame`).** With `mean: false`, one frame per view is used.

- `--frame release` (default): the earliest frame present in both views (a synchronized pair)
- `--frame paper`: the frame used for the paper's numbers (session 1 only)

To reproduce the paper's single-frame results, use `--frame paper`. By default, the release uses
the earliest timestamp common to the left and right views.

```bash
python scripts/run_demo.py --scene demo/session1/floor_nomark/transp --config configs/minimal.yaml --frame paper --out outputs/demo_minimal
```

## Running on the dataset

Put the dataset at `data/LWIRStereoLogistics/` (a symbolic link is fine). Pass a scene folder to
`--scene` and it runs like the demo.

```bash
python scripts/run_demo.py --scene data/LWIRStereoLogistics/session2/piles/mix-rand --out outputs/mix-rand
```

```bash
python scripts/eval.py --pred outputs/mix-rand
```

No script for running many scenes or configurations at once is included. Call `run_demo.py` in a
loop, or write one with the `lwirstereo` package (`prepare()`, `FoundationStereoRunner`,
`metrics.evaluate()`). The latter is faster because the model is loaded only once.

## Evaluation

`eval.py` reads the configuration from `run.yaml`, picks the matching ground truth and mask, and
reports these metrics in mm:

- RMSE and MAE
- median signed error (estimate − ground truth; positive means behind the true surface)
- the fraction of pixels more than 20 mm behind the true surface

The results are also saved to `metrics.yaml`. If the dataset's `results/` has a row for the same
scene and configuration, the paper's values are shown next to them.

The evaluated region is the same as in the dataset README (Evaluation protocol).

| | session 1 | session 2 (piles) |
|---|---|---|
| Region | ROI (80, 270, 40, 170) × scale ∩ mask ∩ estimate > 0 ∩ GT > 0 | mask ∩ estimate > 100 mm ∩ GT > 100 mm |
| GT preprocessing | none | one-pixel holes filled with the 3×3 neighbourhood mean (2 passes) |
| Minimum pixels | 50 (not reported below that) | — |

`--region roi` (ROI only) and `--region fullframe` (whole image) are also available (session 1
only).

No inference or evaluation script for visible stereo is included. The visible rig's ground truth,
masks and results are in the dataset.

## Reproducing the paper's numbers

- The paper's depth maps reproduce bit for bit in the environment above (torch 2.10.0+cu128,
  numpy 2.4.2, OpenCV 4.13).
- The per-scene values behind the paper's tables are in the dataset's `results/`. `eval.py` shows
  them for comparison.
- The code and results of the baselines (SGBM, ACVNet) are not included.

## Rebuilding the ground truth and masks

The dataset ships precomputed ground truth and masks, but they can be rebuilt from the Zivid depth
and the calibration. The rebuilt files are identical to the distributed ones.

```bash
python tools/make_gt.py --dataset data/LWIRStereoLogistics --out rebuilt
```

```bash
python tools/make_masks.py --dataset data/LWIRStereoLogistics --out rebuilt
```

- `make_gt.py`: `gt/` of all scenes (`--scene` for one scene)
- `make_masks.py`: the session-1 masks, from the distributed support planes (`planes*.yaml`).
  `--refit-planes` fits the planes again from the dataset's scenes. floor_nomark then changes
  slightly, because the paper's plane also used a capture that is not in the dataset.
- The session-2 masks were recovered from the evaluation output and cannot be rebuilt.

## Repository layout

```
├─ setup_foundationstereo.sh   checks FoundationStereo and the weights
├─ requirements.txt
├─ configs/                    front-end configurations
├─ scripts/                    run_demo.py, eval.py
├─ lwirstereo/                 front end, inference and evaluation package
│   ├─ dataset.py              reading a scene folder
│   ├─ frontend.py             front end (denoiser.py, tonemapper.py, rectifier.py, fieldscale.py)
│   ├─ fs_runner.py            FoundationStereo inference
│   └─ metrics.py              evaluation
├─ tools/                      rebuilding the ground truth and masks
├─ demo/                       one sample scene
├─ LICENSE                     license of this code
├─ README.md, README.ja.md     README in English and Japanese
├─ licenses/                   licenses of bundled third-party code
├─ data/                       where to put the dataset
└─ FoundationStereo/           git submodule: upstream FoundationStereo at bcd07f9
```

## License

### This code

This code is released under its own license. The terms are those in [`LICENSE`](LICENSE). The
summary below is for convenience only.

Copyright (c) 2026 University of Tsukuba and Toyota Industries Corporation.

**You may**

- use and modify the code for research and education (research and teaching at universities and
  research institutes, and internal research, development and evaluation at companies);
- publish research results obtained with the code or its outputs (such as depth maps) in papers,
  theses and presentations;
- share the code within your own organization;
- fork the repository on GitHub, as long as you do not publish modifications.

**You may not**

- use the code commercially (incorporating it into a product or service, providing services to
  third parties, selling it, using it in contract work, and so on);
- redistribute the code to third parties, including modified versions, uploads to other sites or
  repositories, and bundling with other software;
- use the outputs for anything other than research and education.

**Other terms**

- Cite the paper when you publish research results (see [Citation](#citation)).
- No patent or trademark rights are licensed.
- The code is provided without warranty, including any warranty of non-infringement of
  third-party intellectual property rights. The licensors are not liable for any damages arising
  from its use.
- The license terminates automatically if you breach its terms; you must then stop using the code
  and delete your copies.
- The licensors may discontinue distribution at any time without notice.
- The license is governed by the laws of Japan. Disputes are settled by arbitration in Tokyo under
  the rules of the Japan Commercial Arbitration Association, in Japanese.

Commercial use: contact Shiori Kuno, Toyota Industries Corporation
(shiori.kuno@mail.toyota-shokki.co.jp).

### Demo sample and dataset

`demo/` is part of the dataset and is licensed, like the dataset, under the LWIRStereoLogistics
Dataset License ([`demo/LICENSE.txt`](demo/LICENSE.txt)), not under the code license. For a
summary of the dataset's terms, see the dataset README.

### Third-party code

- FoundationStereo (git submodule referring to the upstream repository, not redistributed): NVIDIA's own license, which permits
  non-commercial use for research or evaluation purposes only. The weights are under the same
  license. See `FoundationStereo/LICENSE`. Inference with FoundationStereo through this code is
  subject to both this code's license and FoundationStereo's license.
- `lwirstereo/fieldscale.py`: bundled unmodified from
  [Fieldscale](https://github.com/HyeonJaeGil/fieldscale) (commit `01e8750`). MIT License
  (`licenses/fieldscale_MIT.txt`).
- DINOv2 (fetched by FoundationStereo at run time): Apache License 2.0.

## Citation

```bibtex
@inproceedings{ishikawa2027lwirstereo,
  title     = {{LWIR} Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through},
  author    = {Ishikawa, Kanoto and Kuno, Shiori and Kitazawa, Kazuma and Hanyu, Ayaka and Soda, Hiroki and Takatani, Tsuyoshi},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

If you use the configurations based on Fieldscale (`fieldscale_orig`, `fieldscale_clahe`), please
also cite the Fieldscale paper.
