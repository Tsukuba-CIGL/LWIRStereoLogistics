"""FoundationStereo inference on a prepared 8-bit pair.

FoundationStereo is not part of this repository: it is the git submodule ./FoundationStereo (or
point LWIR_FS_DIR at an existing checkout), and the 23-51-11 checkpoint is placed by hand in
FoundationStereo/pretrained_models/ (setup_foundationstereo.sh checks both).
"""
import logging
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS_DIR = os.environ.get("LWIR_FS_DIR") or os.path.join(REPO, "FoundationStereo")
DEFAULT_CKPT = os.path.join(FS_DIR, "pretrained_models", "23-51-11", "model_best_bp2.pth")


def _import_fs():
    if not os.path.isdir(os.path.join(FS_DIR, "core")):
        raise FileNotFoundError(f"FoundationStereo not found at {FS_DIR}; run "
                                "git submodule update --init or set LWIR_FS_DIR")
    if FS_DIR not in sys.path:
        sys.path.insert(0, FS_DIR)
    import torch
    from omegaconf import OmegaConf
    from core.utils.utils import InputPadder
    from core.foundation_stereo import FoundationStereo
    from Utils import set_logging_format, set_seed, vis_disparity
    return torch, OmegaConf, InputPadder, FoundationStereo, set_logging_format, set_seed, vis_disparity


class FoundationStereoRunner:
    """Loads the model once; `run` returns disparity [px] and depth [m] for one pair.

    Settings used throughout the paper: checkpoint 23-51-11, 32 refinement iterations,
    no hierarchical inference, mixed precision, non-overlapping pixels removed (set to inf).
    """

    def __init__(self, ckpt=DEFAULT_CKPT, valid_iters=32, hiera=0):
        (self.torch, OmegaConf, self.InputPadder, FoundationStereo,
         set_logging_format, set_seed, self.vis_disparity) = _import_fs()
        set_logging_format()
        set_seed(0)
        self.torch.autograd.set_grad_enabled(False)
        cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt), "cfg.yaml"))
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        self.args = OmegaConf.merge(cfg, OmegaConf.create(dict(hiera=hiera, valid_iters=valid_iters, ckpt_dir=ckpt)))
        logging.info(f"Loading checkpoint {ckpt}")
        self.model = FoundationStereo(self.args)
        self.model.load_state_dict(self.torch.load(ckpt, weights_only=False)["model"])
        self.model.cuda().eval()

    def run(self, left, right, k_text, remove_invisible=True, vis=False):
        """left/right: uint8 HxWx3. k_text: intrinsics file content (3x3 on line 1, baseline [m] on line 2).

        Returns (disparity, depth), plus FoundationStereo's visualization (left image next to the
        colour-coded disparity, before invisible pixels are removed) when vis=True.
        """
        torch = self.torch
        H, W = left.shape[:2]
        t0 = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
        t1 = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
        padder = self.InputPadder(t0.shape, divis_by=32, force_square=False)
        t0, t1 = padder.pad(t0, t1)
        with torch.cuda.amp.autocast(True):
            if not self.args.hiera:
                disp = self.model.forward(t0, t1, iters=self.args.valid_iters, test_mode=True)
            else:
                disp = self.model.run_hierachical(t0, t1, iters=self.args.valid_iters, test_mode=True, small_ratio=0.5)
        disp = padder.unpad(disp.float()).data.cpu().numpy().reshape(H, W)
        image = np.concatenate([left, self.vis_disparity(disp)], axis=1) if vis else None

        if remove_invisible:
            _, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            disp[xx - disp < 0] = np.inf

        lines = k_text.splitlines()
        K = np.array(list(map(float, lines[0].split()))).astype(np.float32).reshape(3, 3)
        baseline = float(lines[1])
        depth = K[0, 0] * baseline / disp
        return (disp, depth, image) if vis else (disp, depth)
