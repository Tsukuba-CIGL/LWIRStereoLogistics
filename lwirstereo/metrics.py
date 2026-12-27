"""Depth error of an LWIR estimate against the dataset's ground truth (dataset README, Evaluation protocol)."""
import numpy as np

ROI = (80, 270, 40, 170)        # x0, x1, y0, y1 at scale 1.0, LWIR rectified/raw frame (session 1)
MIN_PIXELS = 50                 # session 1: scenes with fewer scored pixels are not reported
VALID_MM = 100.0                # session 2: estimate and GT must exceed this depth
BEHIND_MM = 20.0                # "behind": estimate farther than the true surface by more than this
REGIONS = ("objmask", "roi", "fullframe")


def fill_gaps(g, passes=2):
    """Fill the 1-px holes left by projecting the scan (session 2).

    A hole takes the mean of its valid 3x3 neighbours when at least 4 are valid; repeated twice.
    `g` is in mm with 0 = invalid; the result uses the same convention.
    """
    out = np.where(g > 0, g, np.nan)
    h, w = out.shape
    for _ in range(passes):
        bad = ~np.isfinite(out)
        if not bad.any():
            break
        p = np.pad(np.where(np.isfinite(out), out, 0.0), 1)
        q = np.pad(np.isfinite(out).astype(float), 1)
        num = sum(p[i:i + h, j:j + w] for i in range(3) for j in range(3))
        den = sum(q[i:i + h, j:j + w] for i in range(3) for j in range(3))
        out[bad] = np.where(den >= 4, num / np.maximum(den, 1), np.nan)[bad]
    return np.nan_to_num(out)


def scored_pixels(scene, est_mm, rectified=True, scale=2.0, region="objmask"):
    """(est, gt, selection) for the pixels the paper scores."""
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}")
    g = scene.gt(rectified, scale)
    if est_mm.shape != g.shape:
        raise ValueError(f"estimate {est_mm.shape} and GT {g.shape} differ; check rectify/scale")
    if scene.session == 1:
        m = scene.mask(rectified, scale)
        x0, x1, y0, y1 = [int(round(v * scale)) for v in ROI]
        roi = np.zeros(g.shape, bool)
        roi[y0:y1, x0:x1] = True
        sel = (est_mm > 0) & (g > 0)
        if region == "objmask":
            sel &= roi & m
        elif region == "roi":
            sel &= roi
    else:
        if region != "objmask":
            raise ValueError("session 2 is scored inside the object mask only")
        g = fill_gaps(g)
        sel = scene.mask(rectified, scale) & (g > VALID_MM) & np.isfinite(est_mm) & (est_mm > VALID_MM)
    return est_mm, g, sel


def evaluate(scene, depth_m, rectified=True, scale=2.0, region="objmask"):
    """Metrics of one estimate (depth in metres, as saved by run_demo.py) in mm.

    Returns None when a session-1 scene has fewer than MIN_PIXELS scored pixels.
    """
    est, g, sel = scored_pixels(scene, np.asarray(depth_m, np.float64) * 1000.0, rectified, scale, region)
    n = int(sel.sum())
    if scene.session == 1 and n < MIN_PIXELS:
        return None
    e = est[sel] - g[sel]
    return dict(rmse_mm=float(np.sqrt((e ** 2).mean())), mae_mm=float(np.abs(e).mean()),
                median_signed_mm=float(np.median(e)), behind20_pct=float(100.0 * (e > BEHIND_MM).mean()),
                n_pixels=n)
