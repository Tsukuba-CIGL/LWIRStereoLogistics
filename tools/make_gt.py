"""Rebuild the ground-truth depth of the dataset's scenes from the Zivid scans and the calibration.

    python tools/make_gt.py --dataset data/LWIRStereoLogistics --out gt_rebuilt
    python tools/make_gt.py --dataset data/LWIRStereoLogistics --out gt_rebuilt --scene session2/piles/mix-rand

Writes <out>/<session>/<placement>/<item>/gt/ with the same files as the dataset:
  session 1: depth_{rect,raw}_s{1.0,2.0}.png (LWIR, uint16 mm, truncated as in the paper's code),
             depth_visible_rect.png (uint16 mm, rounded)
  session 2: depth_rect_s2.0.tiff, depth_visible_rect.tiff (float32 mm), plus depth_uncoated_*.tiff
             for scenes with zivid_uncoated/
0 = invalid everywhere.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import gtcommon as G


def save_u16(path, g, rounding):
    g = np.nan_to_num(g)
    g = np.clip(np.round(g) if rounding else g, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), g)


def save_f32(path, g):
    Image.fromarray(np.where(np.isfinite(g), g, 0).astype(np.float32), "F").save(path, compression="tiff_deflate")


def build(scene, out):
    gt = out / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    lwir, vis = G.Rig(scene.calib, "lwir"), G.Rig(scene.calib, "visible")
    if scene.session == 1:
        z = G.zivid_depth(scene.path)
        P = G.points_s1(z, lwir)
        for f in ("rect", "raw"):
            for s in (1.0, 2.0):
                save_u16(gt / f"depth_{f}_s{s:.1f}.png", G.render_s1(P, lwir, f, s, G.LWIR_NATIVE), rounding=False)
        save_u16(gt / "depth_visible_rect.png", G.render_s1(G.points_s1(z, vis), vis, "rect", 1.0, G.VISIBLE),
                 rounding=True)
        return
    subs = [("zivid", "")] + ([("zivid_uncoated", "uncoated_")] if (scene.path / "zivid_uncoated").is_dir() else [])
    for sub, pre in subs:
        z = G.zivid_depth(scene.path, sub)
        save_f32(gt / f"depth_{pre}rect_s2.0.tiff", G.render_s2(z, lwir, (512, 640), G.LWIR_NATIVE[1]))
        save_f32(gt / f"depth_{pre}visible_rect.tiff", G.render_s2(z, vis, G.VISIBLE, G.VISIBLE[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", action="append", help="scene path relative to the dataset (repeatable; default all)")
    a = ap.parse_args()
    root = Path(a.dataset)
    rels = a.scene or sorted(str(p.parent.relative_to(root)) for p in root.glob("session*/*/*/meta.yaml"))
    for rel in rels:
        scene = G.Scene(root / rel)
        build(scene, Path(a.out) / rel)
        print(f"  {rel}", flush=True)


if __name__ == "__main__":
    main()
