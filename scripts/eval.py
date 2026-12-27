"""Score a run_demo.py output against the dataset's ground truth.

    python scripts/eval.py --pred outputs/<config tag>/floor_nomark/gear
    python scripts/eval.py --pred <run folder> --region fullframe

Reads run.yaml and depth_meter.npy from --pred, picks the GT and mask that match the
configuration (rectified or not, scale) and prints RMSE, MAE, the median signed error
(estimate - GT; positive = behind the true surface) and the share of pixels more than 20 mm
behind, all in mm. When the dataset's results/ has the same scene and configuration, the
paper's values are printed alongside. The metrics are also written to <pred>/metrics.yaml
(metrics_<region>.yaml for roi / fullframe).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from lwirstereo import FrontendConfig, Scene  # noqa: E402
from lwirstereo.metrics import REGIONS, evaluate  # noqa: E402

PAPER = FrontendConfig()     # results/piles covers the paper's configuration only


def published(scene, cfg, region):
    """The matching row of the dataset's results/ CSVs, or None."""
    res = scene.path.parent.parent.parent / "results"
    if scene.session == 1:
        p = res / f"evaluation_{region}.csv"
        if not p.exists():
            return None
        key = (scene.meta["placement"], scene.meta["item"], cfg.denoise, cfg.tonemap,
               "with-mean" if cfg.mean else "no-mean", "with-rect" if cfg.rectify else "no-rect", cfg.scale)
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r["placement"], r["item"], r["denoise"], r["tonemap"], r["mean"], r["rect"], float(r["scale"])) == key:
                    return dict(rmse_mm=float(r["rmse_mm"]), mae_mm=float(r["mae_mm"]),
                                median_signed_mm=float(r["median_signed_mm"]), n_pixels=int(r["common_pixels"]))
        return None
    p = res / "piles" / "piles_eval.csv"
    if cfg != PAPER or region != "objmask" or not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item"] == scene.meta["item"] and r["rig"] == "lwir":
                return dict(rmse_mm=float(r["rmse_mm"]), median_signed_mm=float(r["median_signed_mm"]),
                            behind20_pct=float(r["behind20_pct"]), n_pixels=int(r["n_pixels"]))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True, help="output folder of run_demo.py")
    ap.add_argument("--region", choices=REGIONS, default="objmask",
                    help="objmask: ROI and object mask (the paper's metric); roi: ROI only; "
                         "fullframe: whole frame. roi/fullframe are session 1 only")
    ap.add_argument("--scene", help="scene folder, if it moved since run_demo.py (default: from run.yaml)")
    a = ap.parse_args()

    pred = Path(a.pred)
    with open(pred / "run.yaml", encoding="utf-8") as fh:
        run = yaml.safe_load(fh)
    scene = Scene(a.scene or run["scene"])
    cfg = FrontendConfig(**run["config"])
    depth = np.load(pred / "depth_meter.npy")

    m = evaluate(scene, depth, cfg.rectify, cfg.scale, a.region)
    print(f"scene  {scene.name}\nconfig {cfg.tag}\nregion {a.region}")
    if m is None:
        print("fewer than 50 scored pixels: not reported in the paper")
        return
    ref = published(scene, cfg, a.region)
    note = ""
    if ref is not None and run.get("frame_rule") == "release" and scene.session == 1:
        note = "  (paper used a different single frame; rerun with --frame paper to compare)"
    print(f"\n{'':20s}{'this run':>12s}{'paper' if ref else '':>12s}{note}")
    labels = dict(rmse_mm="RMSE [mm]", mae_mm="MAE [mm]", median_signed_mm="median signed [mm]",
                  behind20_pct="> 20 mm behind [%]", n_pixels="pixels")
    for k, lab in labels.items():
        v = m[k]
        s = f"{v:12d}" if k == "n_pixels" else f"{v:12.3f}"
        r = "" if ref is None or k not in ref else (f"{ref[k]:12d}" if k == "n_pixels" else f"{ref[k]:12.3f}")
        print(f"{lab:20s}{s}{r}")

    out = dict(scene=scene.name, config=cfg.tag, region=a.region, **{k: round(v, 4) for k, v in m.items()})
    if ref is not None:
        out["paper"] = ref
    name = "metrics.yaml" if a.region == "objmask" else f"metrics_{a.region}.yaml"
    with open(pred / name, "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)


if __name__ == "__main__":
    main()
