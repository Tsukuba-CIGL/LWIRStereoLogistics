"""Tone mapping of LWIR frames to the 8-bit 3-channel input FoundationStereo expects.

Each operator takes the left and right images and maps each one with its own range;
the output is uint8 BGR (three identical channels).
"""
import cv2
import numpy as np

from .fieldscale import Fieldscale


def float_to_uint8(img_float: np.ndarray) -> np.ndarray:
    img_float = np.clip(img_float, 0.0, 1.0)
    img_8bit = (img_float * 255).astype(np.uint8)
    return cv2.cvtColor(img_8bit, cv2.COLOR_GRAY2BGR)


def build_linear(vmin, vmax):
    """Map [vmin, vmax] linearly to [0, 1]."""
    def transform(image):
        if vmin == vmax:
            return np.full_like(image, 0.5, dtype=np.float32)
        res = (image.astype(np.float32) - vmin) / (vmax - vmin)
        return np.clip(res, 0, 1)
    return transform


def build_gamma(vmin, vmax, gamma=1 / 2.2):
    """Map [vmin, vmax] linearly to [0, 1], then apply a power curve."""
    def transform(image):
        if vmin == vmax:
            return np.full_like(image, 0.5, dtype=np.float32)
        res = (image.astype(np.float32) - vmin) / (vmax - vmin)
        res = np.clip(res, 0, 1)
        res = np.power(res, gamma)
        return np.clip(res, 0, 1)
    return transform


def build_sigmoid(vmin, vmax, scale_factor=4):
    """Logistic curve centred on the middle of [vmin, vmax]."""
    def transform(image):
        if vmin == vmax:
            return np.full_like(image, 0.5, dtype=np.float32)
        scale = (vmax - vmin) / scale_factor
        shift = (vmax + vmin) / 2
        res = 1 / (1 + np.exp(-((image.astype(np.float32) - shift) / scale)))
        return np.clip(res, 0, 1)
    return transform


def build_equalize(image, bins=256):
    """Histogram equalization fitted on `image`, applied with linear interpolation."""
    img_flat = image.astype(np.float32).ravel()
    min_val, max_val = np.min(img_flat), np.max(img_flat)
    if min_val == max_val:
        return lambda x: np.full_like(x, 0.5, dtype=np.float32)

    bin_edges = np.linspace(min_val, max_val, bins + 1)
    hist, _ = np.histogram(img_flat, bins=bin_edges)
    cdf = np.cumsum(hist)

    cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0      # OpenCV-style normalization
    denom = img_flat.size - cdf_min
    if denom == 0:
        return lambda x: np.zeros_like(x, dtype=np.float32)
    lut_values = np.insert((cdf - cdf_min) / denom, 0, 0.0)

    def transform(new_image):
        return np.interp(new_image, bin_edges, lut_values).astype(np.float32)
    return transform


def build_equalize_gamma(image, bins=256, gamma=2.2):
    """Histogram equalization followed by a power curve."""
    equalize_transform = build_equalize(image, bins)

    def transform(new_image):
        return np.clip(np.power(equalize_transform(new_image), gamma), 0, 1)
    return transform


def linear_minmax(left, right):
    return (float_to_uint8(build_linear(left.min(), left.max())(left)),
            float_to_uint8(build_linear(right.min(), right.max())(right)))


def linear_1_99(left, right):
    return (float_to_uint8(build_linear(np.percentile(left, 1), np.percentile(left, 99))(left)),
            float_to_uint8(build_linear(np.percentile(right, 1), np.percentile(right, 99))(right)))


def gamma20(left, right):
    return (float_to_uint8(build_gamma(np.percentile(left, 1), np.percentile(left, 99), gamma=2.0)(left)),
            float_to_uint8(build_gamma(np.percentile(right, 1), np.percentile(right, 99), gamma=2.0)(right)))


def sigmoid(left, right):
    return (float_to_uint8(build_sigmoid(np.percentile(left, 1), np.percentile(left, 99), scale_factor=4)(left)),
            float_to_uint8(build_sigmoid(np.percentile(right, 1), np.percentile(right, 99), scale_factor=4)(right)))


def equalize(left, right):
    return (float_to_uint8(build_equalize(left, bins=4096)(left)),
            float_to_uint8(build_equalize(right, bins=4096)(right)))


def equalize_gamma05(left, right):
    return (float_to_uint8(build_equalize_gamma(left, bins=4096, gamma=0.5)(left)),
            float_to_uint8(build_equalize_gamma(right, bins=4096, gamma=0.5)(right)))


def _fieldscale(left, right, clahe):
    fs = Fieldscale(max_diff=0.1, min_diff=0.1, iteration=7, gamma=1.5, clahe=clahe, video=False)
    return cv2.cvtColor(fs(left), cv2.COLOR_GRAY2BGR), cv2.cvtColor(fs(right), cv2.COLOR_GRAY2BGR)


def fieldscale_orig(left, right):
    return _fieldscale(left, right, clahe=False)


def fieldscale_clahe(left, right):
    return _fieldscale(left, right, clahe=True)


# keys are the names used in the configs and in results/evaluation_*.csv
TONEMAPS = {
    "linear_minmax": linear_minmax,
    "linear_1-99": linear_1_99,
    "gamma20": gamma20,
    "sigmoid": sigmoid,
    "equalize": equalize,
    "equalize_gamma05": equalize_gamma05,
    "fieldscale_orig": fieldscale_orig,
    "fieldscale_clahe": fieldscale_clahe,
}
