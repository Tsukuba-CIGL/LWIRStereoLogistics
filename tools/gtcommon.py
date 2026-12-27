"""Ground-truth construction shared by make_gt.py and make_masks.py.

The Zivid depth of a scene is turned into points in a rig's left-camera frame and z-buffered into
that rig's rectified (R1, P1) or unrectified (K, D) image. The arithmetic follows the code that
produced the paper's numbers, including where the two sessions differ:
  session 1: Zivid pixels undistorted with the scanner's distortion
  session 2: Zivid pixels back-projected with a pinhole model
"""
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lwirstereo import Scene  # noqa: E402

LWIR_NATIVE = (256, 320)          # h, w at scale 1.0
VISIBLE = (1200, 1920)
LWIR_ROI = (80, 270, 40, 170)     # x0, x1, y0, y1 at scale 1.0
VISIBLE_ROI = (600, 1500, 330, 900)


class Rig:
    """Calibration of one rig against the scanner: LWIR left (`lwir`) or visible left (`visible`)."""

    def __init__(self, calib, rig):
        j = json.load(open(Path(calib) / f"{rig}_zivid.json", encoding="utf-8"))
        self.K0 = np.array(j["camera1"]["intrinsic_matrix"], float)
        self.D0 = np.array(j["camera1"]["distortion_coefficients"], float).ravel()
        self.KZ = np.array(j["camera2"]["intrinsic_matrix"], float)
        self.DZ = np.array(j["camera2"]["distortion_coefficients"], float).ravel()
        self.R = np.array(j["extrinsic_parameters"]["rotation_matrix"], float)
        self.T = np.array(j["extrinsic_parameters"]["translation_vector"], float).ravel()
        s = yaml.safe_load(open(Path(calib) / rig / "stereo_params.yaml", encoding="utf-8"))
        rec = s.get("rectify", s)
        self.R1 = np.array(rec["R1"], float)
        self.P1 = np.array(rec["P1"], float)


def zivid_depth(scene_dir, sub="zivid"):
    p = sorted(glob.glob(os.path.join(scene_dir, sub, "*depth.png")))
    if not p:
        raise FileNotFoundError(os.path.join(scene_dir, sub, "depth.png"))
    return cv2.imread(p[0], cv2.IMREAD_UNCHANGED)


# ---------------------------------------------------------------- session 1
def points_s1(depth_png, rig):
    """Zivid depth [mm] -> points in the rig's left-camera frame [mm], 3xN."""
    d = depth_png.astype(np.float32)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    und = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float32), rig.KZ, rig.DZ).reshape(-1, 2)
    z = d.flatten().astype(np.float64)
    ok = z > 0
    P = rig.R.T @ np.stack([und[:, 0] * z, und[:, 1] * z, z], 0) + (-rig.R.T @ rig.T.reshape(3, 1))
    return P[:, ok & (P[2] > 0)]


def render_s1(P, rig, frame, scale, shape):
    """z-buffer points into 'rect' or 'raw' at `scale`; mm, 0 = invalid."""
    H, W = int(shape[0] * scale), int(shape[1] * scale)
    if frame == "rect":
        Pr = P.T @ rig.R1.T
        z = Pr[:, 2]
        u = (Pr[:, 0] * rig.P1[0, 0] / np.maximum(z, 1e-6) + rig.P1[0, 2]) * scale
        v = (Pr[:, 1] * rig.P1[1, 1] / np.maximum(z, 1e-6) + rig.P1[1, 2]) * scale
    else:
        K = rig.K0.copy()
        K[0, 0] *= scale; K[1, 1] *= scale; K[0, 2] *= scale; K[1, 2] *= scale
        pr, _ = cv2.projectPoints(P.T, np.zeros((3, 1)), np.zeros((3, 1)), K, rig.D0)
        pr = pr.reshape(-1, 2)
        u, v, z = pr[:, 0], pr[:, 1], P[2]
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z > 1)
    out = np.full((H, W), np.inf)
    np.minimum.at(out, (vi[m], ui[m]), z[m])
    return np.where(np.isfinite(out), out, 0.0)


# ---------------------------------------------------------------- session 2
def render_s2(depth_png, rig, shape, native_w):
    """Zivid depth [mm] -> depth in the rig's rectified frame at `shape`; mm, 0 = invalid."""
    d = depth_png.astype(np.float64)
    ys, xs = np.nonzero(d > 0)
    z = d[ys, xs]
    pts = np.stack([(xs - rig.KZ[0, 2]) * z / rig.KZ[0, 0], (ys - rig.KZ[1, 2]) * z / rig.KZ[1, 1], z], 1)
    P = ((pts - rig.T) @ rig.R) @ rig.R1.T
    zz = P[:, 2]
    ok = zz > 1.0
    P, zz = P[ok], zz[ok]
    h, w = shape
    sc = w / native_w
    u = (P[:, 0] * rig.P1[0, 0] / zz + rig.P1[0, 2]) * sc
    v = (P[:, 1] * rig.P1[1, 1] / zz + rig.P1[1, 2]) * sc
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    m = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = np.full((h, w), np.inf)
    np.minimum.at(out, (vi[m], ui[m]), zz[m])
    return np.where(np.isfinite(out), out, 0.0)


# ---------------------------------------------------------------- planes and masks (session 1)
def backproject(g, rig, frame):
    """Depth image -> X, Y [mm] of every pixel in the frame's camera coordinates."""
    H, W = g.shape
    ys, xs = np.mgrid[0:H, 0:W]
    if frame == "rect":
        return (xs - rig.P1[0, 2]) * g / rig.P1[0, 0], (ys - rig.P1[1, 2]) * g / rig.P1[1, 1]
    und = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], -1).reshape(-1, 1, 2).astype(np.float32),
                              rig.K0, rig.D0).reshape(H, W, 2)
    return und[..., 0] * g, und[..., 1] * g


def plane_distance(g, rig, frame, plane):
    """Signed distance [mm] of every pixel from the support plane (positive towards the camera)."""
    n, c = np.array(plane["normal"]), np.array(plane["centroid_mm"])
    X, Y = backproject(g, rig, frame)
    return (X - c[0]) * n[0] + (Y - c[1]) * n[1] + (g - c[2]) * n[2]


def fit_plane(pts, thr=3.0, iters=300):
    """RANSAC (thr mm) followed by SVD refits; normal oriented towards the camera."""
    rng = np.random.default_rng(0)
    best = None
    N = len(pts)
    for _ in range(iters):
        a, b, c = pts[rng.choice(N, 3, replace=False)]
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-9:
            continue
        n = n / L
        inl = np.abs((pts - a) @ n) < thr
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), inl)
    inl = best[1]
    for _ in range(6):
        q = pts[inl]; c = q.mean(0)
        n = np.linalg.svd(q - c, full_matrices=False)[2][-1]; n = n / np.linalg.norm(n)
        inl = np.abs((pts - c) @ n) < thr
    q = pts[inl]; c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][-1]; n = n / np.linalg.norm(n)
    if n @ (-c) < 0:
        n = -n
    return n, c, int(inl.sum()), float(np.std((q - c) @ n))


def fit_support_plane(gts, rig, frame, roi):
    """Plane of the placement's support surface from the GT of all its scenes.

    Per pixel the farthest surface over the scenes (which removes the goods), restricted to the
    ROI and to depth > 100 mm, keeping the farthest 60 %; then fit_plane.
    """
    acc = np.zeros(gts[0].shape)
    for g in gts:
        acc = np.maximum(acc, g)
    x0, x1, y0, y1 = roi
    sel = np.zeros(acc.shape, bool)
    sel[y0:y1, x0:x1] = True
    sel &= acc > 100
    X, Y = backproject(acc, rig, frame)
    z = acc[sel]
    keep = z > np.percentile(z, 40)
    return fit_plane(np.stack([X[sel][keep], Y[sel][keep], z[keep]], 1))


def session1_scenes(dataset):
    """{placement: [Scene, ...]} for session 1, in scenes.csv order."""
    out = {}
    root = Path(dataset) / "session1"
    for place in ("floor_nomark", "floor_mark", "container_nomark", "container_mark"):
        if (root / place).is_dir():
            out[place] = [Scene(p) for p in sorted((root / place).iterdir()) if (p / "meta.yaml").exists()]
    return out
