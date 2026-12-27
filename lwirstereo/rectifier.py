"""Stereo rectification at an arbitrary upsampling scale."""
import cv2
import numpy as np


class StereoRectifier:
    """Rectify an LWIR pair that has been upsampled by `scale`.

    `params` is the content of calib/lwir/stereo_params.yaml (K1, D1, K2, D2, R, T, image_size).
    R1/R2/P1/P2 are recomputed with cv2.stereoRectify at the native size, and the camera
    matrices and projections are scaled so the maps go from the upsampled input to the
    upsampled rectified output.
    """

    def __init__(self, params, scale=1.0):
        self.K1 = np.asarray(params["K1"], dtype=np.float64)
        self.D1 = np.asarray(params["D1"], dtype=np.float64).reshape(-1, 1)
        self.K2 = np.asarray(params["K2"], dtype=np.float64)
        self.D2 = np.asarray(params["D2"], dtype=np.float64).reshape(-1, 1)
        self.R = np.asarray(params["R"], dtype=np.float64)
        self.T = np.asarray(params["T"], dtype=np.float64).reshape(3, 1)
        img_size = params["image_size"]
        if isinstance(img_size, dict):
            self.size = (int(img_size["width"]), int(img_size["height"]))
        else:
            self.size = (int(img_size[0]), int(img_size[1]))

        alpha = float(params.get("alpha", 0.0))
        flags = getattr(cv2, str(params.get("flags", "CALIB_ZERO_DISPARITY")), cv2.CALIB_ZERO_DISPARITY)
        (self.R1, self.R2, self.P1, self.P2, self.Q, _, _) = cv2.stereoRectify(
            self.K1, self.D1, self.K2, self.D2, self.size, self.R, self.T, flags=flags, alpha=alpha)

        self.scale = float(scale)
        self.out_size = (int(self.size[0] * self.scale), int(self.size[1] * self.scale))
        K1s, K2s = self._scaled(self.K1), self._scaled(self.K2)
        self.P1s, self.P2s = self._scaled(self.P1), self._scaled(self.P2)
        self.P1s[0, 3] *= self.scale
        self.P2s[0, 3] *= self.scale
        self.map1 = cv2.initUndistortRectifyMap(K1s, self.D1, self.R1, self.P1s, self.out_size, m1type=cv2.CV_16SC2)
        self.map2 = cv2.initUndistortRectifyMap(K2s, self.D2, self.R2, self.P2s, self.out_size, m1type=cv2.CV_16SC2)

    def _scaled(self, M):
        M = M.copy()
        M[0, 0] *= self.scale
        M[1, 1] *= self.scale
        M[0, 2] *= self.scale
        M[1, 2] *= self.scale
        return M

    def k_text(self, baseline_text):
        """FoundationStereo intrinsics file for the rectified, scaled left image.

        Line 1 is the 3x3 matrix from the scaled P1 (6 decimals), followed by the baseline
        line(s) of calib/lwir/K.txt verbatim. The depth of every configuration, rectified or
        not, is computed from this file.
        """
        P = self.P1s
        return (f"{P[0, 0]:.6f} 0.000000 {P[0, 2]:.6f} 0.000000 {P[1, 1]:.6f} {P[1, 2]:.6f} "
                f"0.000000 0.000000 1.000000\n" + baseline_text)

    def rectify(self, left, right):
        for img in (left, right):
            if img.shape[1::-1] != self.out_size:
                raise ValueError(f"image size {img.shape[1::-1]} does not match scale {self.scale}: {self.out_size}")
        return (cv2.remap(left, *self.map1, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                cv2.remap(right, *self.map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
