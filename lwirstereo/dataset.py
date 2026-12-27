"""Access to one scene folder of the LWIRStereoLogistics dataset."""
import os
from pathlib import Path

import cv2
import numpy as np
import yaml


class Scene:
    """A scene folder, e.g. <dataset>/session1/floor_nomark/gear or <dataset>/session2/piles/mix-rand.

    The session's calibration is two levels up (<session>/calib/).
    """

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path / "meta.yaml", encoding="utf-8") as fh:
            self.meta = yaml.safe_load(fh)
        self.calib = self.path.parent.parent / "calib"
        if not self.calib.is_dir():
            raise FileNotFoundError(f"calibration not found: {self.calib}")

    @property
    def name(self):
        return f"{self.meta['placement']}/{self.meta['item']}"

    @property
    def session(self):
        return int(self.meta["session"])

    def stereo_params(self):
        with open(self.calib / "lwir" / "stereo_params.yaml", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def baseline_text(self):
        """Everything after line 1 of calib/lwir/K.txt (the baseline in metres)."""
        with open(self.calib / "lwir" / "K.txt", encoding="utf-8") as fh:
            return "".join(fh.readlines()[1:])

    def frames(self, side):
        return sorted(n for n in os.listdir(self.path / "thermal" / side) if n.lower().endswith(".tiff"))

    def single_frame(self, which="release"):
        """File names (left, right) used without temporal averaging.

        "release": the earliest timestamp present on both sides (a synchronized pair).
        "paper":   the frames the paper's numbers used (session 1 only, see README).
        """
        th = self.meta["thermal"]
        if which == "release":
            return th["no_mean_frame"], th["no_mean_frame"]
        if which == "paper":
            if "no_mean_frame_paper" not in th:
                raise ValueError(f"{self.name}: no paper frame recorded (the paper used temporal averaging here)")
            return th["no_mean_frame_paper"]["left"], th["no_mean_frame_paper"]["right"]
        raise ValueError("which must be 'release' or 'paper'")

    def load_thermal(self, use_mean, frame="release"):
        """Lists of frames (left, right): every frame when averaging, else the single uint16 pair.

        A scene may carry its temporal mean precomputed in thermal_mean/{left,right}.npy (float64,
        the demo sample does); averaging then returns that one image per side, which gives the
        same result as averaging the frames.
        """
        mean_dir = self.path / "thermal_mean"
        if use_mean and mean_dir.is_dir():
            return [np.load(mean_dir / "left.npy")], [np.load(mean_dir / "right.npy")]
        if use_mean:
            names = {s: self.frames(s) for s in ("left", "right")}
        else:
            l, r = self.single_frame(frame)
            names = {"left": [l], "right": [r]}
        return tuple([cv2.imread(str(self.path / "thermal" / s / n), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
                      for n in names[s]] for s in ("left", "right"))

    # ground truth and masks (see the dataset README for which file goes with which configuration)
    def gt(self, rectified=True, scale=2.0):
        """GT depth in mm (float64, 0 = invalid) in the frame of an LWIR estimate."""
        if self.session == 1:
            p = self.path / "gt" / f"depth_{'rect' if rectified else 'raw'}_s{scale:.1f}.png"
        else:
            if not (rectified and scale == 2.0):
                raise ValueError("session 2 provides GT for the rectified 2x configuration only")
            p = self.path / "gt" / "depth_rect_s2.0.tiff"
        g = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if g is None:
            raise FileNotFoundError(p)
        return g.astype(np.float64)

    def mask(self, rectified=True, scale=2.0):
        """Object mask (bool) at the size of the matching GT."""
        if self.session == 1:
            m = cv2.imread(str(self.path / "mask" / f"object_{'rect' if rectified else 'raw'}.png"), cv2.IMREAD_UNCHANGED)
            if scale != 1.0:
                h, w = m.shape
                m = cv2.resize(m, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_NEAREST)
        else:
            m = cv2.imread(str(self.path / "mask" / "object_rect_s2.0.png"), cv2.IMREAD_UNCHANGED)
        return m > 0
