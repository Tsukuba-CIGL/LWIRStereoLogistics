"""Rebuild the session-1 object masks from the ground truth and the support planes.

    python tools/make_masks.py --dataset data/LWIRStereoLogistics --out masks_rebuilt
    python tools/make_masks.py --dataset data/LWIRStereoLogistics --out masks_rebuilt --refit-planes

A pixel is in the mask when its signed distance from the placement's support plane exceeds a margin
(floor 5 mm, container 20 mm, `margin_mm` in planes.yaml); the result is closed with a 3x3 element.
  LWIR (object_rect.png, object_raw.png): from the scale-1.0 GT; the margin is capped at half the
      95th-percentile object height inside the ROI (rectified frame), and the mask is kept within
      one pixel of valid GT.
  visible (object_visible_rect.png): from the visible GT before rounding, no cap.
The planes are read from session1/planes.yaml and planes_visible.yaml. --refit-planes fits them
again from the scenes in the dataset; floor_nomark then differs slightly, because the paper's plane
also used a capture that is not part of the dataset (n_scenes in planes.yaml).

Session-2 masks are not rebuilt: they were recovered from the evaluation output (see the dataset README).
Writes <out>/session1/<placement>/<item>/mask/ and <out>/session1/margins.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

import gtcommon as G

HMIN = 5.0          # mm, heights below this are support-plane noise when estimating the object height


def capped_margin(g, dist, margin):
    x0, x1, y0, y1 = G.LWIR_ROI
    sel = np.zeros(g.shape, bool)
    sel[y0:y1, x0:x1] = True
    sel &= (g > 100) & (dist > HMIN)
    if not sel.any():
        return float(margin), float("nan")
    h95 = float(np.percentile(dist[sel], 95))
    return float(min(margin, round(0.5 * h95, 1))), h95


def close3(m):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refit-planes", action="store_true", help="fit the support planes again from the dataset's scenes")
    a = ap.parse_args()
    root, out = Path(a.dataset), Path(a.out)
    planes = yaml.safe_load(open(root / "session1" / "planes.yaml", encoding="utf-8"))
    vplanes = yaml.safe_load(open(root / "session1" / "planes_visible.yaml", encoding="utf-8"))
    rows = []
    for place, scenes in G.session1_scenes(root).items():
        lwir, vis = G.Rig(scenes[0].calib, "lwir"), G.Rig(scenes[0].calib, "visible")
        lgt = {s.meta["item"]: {f: s.gt(f == "rect", 1.0) for f in ("rect", "raw")} for s in scenes}
        vgt = {s.meta["item"]: G.render_s1(G.points_s1(G.zivid_depth(s.path), vis), vis, "rect", 1.0, G.VISIBLE)
               for s in scenes}
        margin = planes[place]["rect"]["margin_mm"]
        lp = {f: planes[place][f] for f in ("rect", "raw")}
        vp = vplanes[place]
        if a.refit_planes:
            for f in ("rect", "raw"):
                n, c, _, _ = G.fit_support_plane([g[f] for g in lgt.values()], lwir, f, G.LWIR_ROI)
                lp[f] = dict(normal=n.tolist(), centroid_mm=c.tolist())
            n, c, _, _ = G.fit_support_plane(list(vgt.values()), vis, "rect", G.VISIBLE_ROI)
            vp = dict(normal=n.tolist(), centroid_mm=c.tolist(), margin_mm=vp["margin_mm"])
        for s in scenes:
            item = s.meta["item"]
            md = out / "session1" / place / item / "mask"
            md.mkdir(parents=True, exist_ok=True)
            dist = {f: G.plane_distance(lgt[item][f], lwir, f, lp[f]) for f in ("rect", "raw")}
            me, h95 = capped_margin(lgt[item]["rect"], dist["rect"], margin)
            for f in ("rect", "raw"):
                g = lgt[item][f]
                m = close3((g > 100) & (dist[f] > me))
                m &= cv2.dilate((g > 100).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                cv2.imwrite(str(md / f"object_{f}.png"), (m * 255).astype(np.uint8))
            gv = vgt[item]
            mv = close3((gv > 100) & (G.plane_distance(gv, vis, "rect", vp) > vp["margin_mm"]))
            cv2.imwrite(str(md / "object_visible_rect.png"), (mv * 255).astype(np.uint8))
            rows.append(dict(placement=place, item=item, margin_mm=margin, margin_eff_mm=me,
                             height_p95_mm=round(h95, 1)))
            print(f"  {place}/{item:13s} margin {me:g} mm", flush=True)
    with open(out / "session1" / "margins.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
