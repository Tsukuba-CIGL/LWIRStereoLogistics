"""Run the LWIR front end and FoundationStereo on one scene.

    python scripts/run_demo.py --scene data/LWIRStereoLogistics/session1/floor_nomark/gear
    python scripts/run_demo.py --scene <scene> --config configs/minimal.yaml --frame paper

Writes to --out (default outputs/<config tag>/<placement>/<item>/):
    left_8bit.png, right_8bit.png   the images given to the model
    disp.npy                        disparity [px], inf where the right view has no overlap
    depth_meter.npy                 depth [m] in the LWIR left frame (rectified or not, as configured)
    vis.png                         left image and colour-coded disparity
    run.yaml                        scene, configuration, frames and software versions (read by eval.py)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from lwirstereo import FrontendConfig, Scene, prepare  # noqa: E402
from lwirstereo import fs_runner  # noqa: E402


def fs_commit():
    try:
        return subprocess.run(["git", "-C", fs_runner.FS_DIR, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True, help="scene folder of the dataset (or the demo sample)")
    ap.add_argument("--config", default=str(REPO / "configs" / "full.yaml"), help="front-end configuration")
    ap.add_argument("--frame", choices=("release", "paper"), default="release",
                    help="frame used without temporal averaging: earliest synchronized pair (release) "
                         "or the frame the paper used (paper, session 1)")
    ap.add_argument("--out", help="output folder (default outputs/<config tag>/<placement>/<item>)")
    ap.add_argument("--ckpt", default=fs_runner.DEFAULT_CKPT, help="FoundationStereo checkpoint")
    a = ap.parse_args()

    scene = Scene(a.scene)
    with open(a.config, encoding="utf-8") as fh:
        cfg = FrontendConfig(**yaml.safe_load(fh))
    out = Path(a.out) if a.out else REPO / "outputs" / cfg.tag / scene.meta["placement"] / scene.meta["item"]
    out.mkdir(parents=True, exist_ok=True)
    print(f"scene {scene.name}  config {cfg.tag}")

    left, right, k_text = prepare(scene, cfg, a.frame)
    cv2.imwrite(str(out / "left_8bit.png"), left)
    cv2.imwrite(str(out / "right_8bit.png"), right)

    runner = fs_runner.FoundationStereoRunner(a.ckpt)
    disp, depth, vis = runner.run(left, right, k_text, vis=True)
    np.save(out / "disp.npy", disp)
    np.save(out / "depth_meter.npy", depth)
    cv2.imwrite(str(out / "vis.png"), vis[..., ::-1])       # vis_disparity returns RGB

    import torch
    frames = ({"left": "temporal mean", "right": "temporal mean"} if cfg.mean else
              dict(zip(("left", "right"), scene.single_frame(a.frame))))
    run = dict(scene=str(scene.path.resolve()), session=scene.session, placement=scene.meta["placement"],
               item=scene.meta["item"], config=dict(denoise=cfg.denoise, tonemap=cfg.tonemap, mean=cfg.mean,
                                                   rectify=cfg.rectify, scale=cfg.scale),
               frame_rule=None if cfg.mean else a.frame, frames=frames,
               checkpoint=os.path.abspath(a.ckpt), foundationstereo_commit=fs_commit(),
               versions=dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
                             opencv=cv2.__version__))
    with open(out / "run.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(run, fh, sort_keys=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
