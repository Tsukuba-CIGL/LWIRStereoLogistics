"""Stripe (fixed-pattern column) noise removal for LWIR frames."""
import cv2
import numpy as np


def denoise_stripe_thresh(img, mode, sigma, thresh):
    """Remove column (or row) stripe noise.

    The high-frequency component along each row is the image minus its 1-D Gaussian low-pass.
    Per column, the mean of that component over the pixels whose magnitude is below `thresh`
    is the stripe offset, which is subtracted (keeping the overall level).

    mode: "col" or "row"; sigma: std of the 1-D Gaussian; thresh: magnitude threshold.

    Note: the arithmetic follows the input dtype. The paper's pipeline feeds the float64
    temporal mean; without temporal averaging it feeds a raw uint16 frame, where `img - img_lp`
    wraps around. That behaviour is part of the published numbers and is kept as is.
    """
    if mode == "col":
        meanaxis, ksize, sigmaX, sigmaY = 0, (0, 1), sigma, 0.0
    elif mode == "row":
        meanaxis, ksize, sigmaX, sigmaY = 1, (1, 0), 0.0, sigma
    else:
        raise ValueError("mode must be 'col' or 'row'")
    img_lp = cv2.GaussianBlur(img, ksize=ksize, sigmaX=sigmaX, sigmaY=sigmaY, borderType=cv2.BORDER_REPLICATE)
    img_hp = img - img_lp

    mask = np.abs(img_hp) < thresh
    img_hp_masked = img_hp * mask
    img_hp_masked_colsum = img_hp_masked.sum(axis=meanaxis, keepdims=True)
    img_hp_masked_colcount = mask.sum(axis=meanaxis, keepdims=True)
    img_hp_masked_colcount = np.maximum(img_hp_masked_colcount, 1)  # avoid division by zero
    img_hp_colmean = img_hp_masked_colsum / img_hp_masked_colcount

    img_denoised = img - img_hp_colmean + img_hp_colmean.mean()
    return img_denoised


def no_denoise(img):
    return img


DENOISERS = {
    "denoise_stripe_thresh": lambda img: denoise_stripe_thresh(img, mode="col", sigma=5, thresh=15),
    "no_denoise": no_denoise,
}
