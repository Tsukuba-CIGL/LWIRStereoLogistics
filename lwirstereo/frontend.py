"""The LWIR front end: temporal mean, stripe denoising, upsampling, rectification, tone mapping."""
from dataclasses import dataclass

import cv2
import numpy as np

from .denoiser import DENOISERS
from .rectifier import StereoRectifier
from .tonemapper import TONEMAPS


@dataclass
class FrontendConfig:
    """One front-end configuration. Values use the names of results/evaluation_*.csv."""
    denoise: str = "denoise_stripe_thresh"     # or "no_denoise"
    tonemap: str = "linear_minmax"             # see tonemapper.TONEMAPS
    mean: bool = True                          # temporal mean over all frames of each view
    rectify: bool = True
    scale: float = 2.0                         # cubic upsampling factor (1.0 = none)

    def __post_init__(self):
        if self.denoise not in DENOISERS:
            raise ValueError(f"unknown denoise {self.denoise!r}; use one of {sorted(DENOISERS)}")
        if self.tonemap not in TONEMAPS:
            raise ValueError(f"unknown tonemap {self.tonemap!r}; use one of {sorted(TONEMAPS)}")
        self.scale = float(self.scale)

    @property
    def tag(self):
        """Path-style name, as in results/evaluation_*.csv: denoise/tonemap/mean/rect/scale."""
        return "/".join([self.denoise, self.tonemap, "with-mean" if self.mean else "no-mean",
                         "with-rect" if self.rectify else "no-rect", f"scale_{self.scale}"])


def upsample(img, scale):
    if scale <= 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def run_frontend(left_imgs, right_imgs, cfg, rectifier):
    """Lists of raw uint16 frames -> 8-bit BGR pair for the stereo model.

    `rectifier` must be a StereoRectifier built for cfg.scale; without averaging only the
    first frame of each list is used.
    """
    if cfg.mean:
        left = np.mean(np.stack(left_imgs, axis=0), axis=0)
        right = np.mean(np.stack(right_imgs, axis=0), axis=0)
    else:
        left, right = left_imgs[0], right_imgs[0]

    denoise = DENOISERS[cfg.denoise]
    left, right = denoise(left), denoise(right)

    left, right = upsample(left, cfg.scale), upsample(right, cfg.scale)

    if cfg.rectify:
        left, right = rectifier.rectify(left, right)

    return TONEMAPS[cfg.tonemap](left, right)


def prepare(scene, cfg, frame="release"):
    """Run the front end on a dataset Scene. Returns (left_8bit, right_8bit, k_text)."""
    rectifier = StereoRectifier(scene.stereo_params(), cfg.scale)
    left_imgs, right_imgs = scene.load_thermal(cfg.mean, frame)
    left, right = run_frontend(left_imgs, right_imgs, cfg, rectifier)
    return left, right, rectifier.k_text(scene.baseline_text())
