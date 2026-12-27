#!/usr/bin/env bash
# Check FoundationStereo and the 23-51-11 checkpoint.
#
#     bash setup_foundationstereo.sh
#     LWIR_FS_DIR=/path/to/FoundationStereo bash setup_foundationstereo.sh
#
# FoundationStereo (NVlabs, unmodified) is the git submodule ./FoundationStereo, pinned to the
# commit the paper used. If the submodule has not been fetched yet, this script fetches it.
# With LWIR_FS_DIR set, the script only reports the commit of that checkout and does not change it.
#
# The checkpoint is not downloaded by this script. Get the folder "23-51-11" from the Model Weights
# section of FoundationStereo/readme.md and put it at FoundationStereo/pretrained_models/23-51-11/,
# then run this script again to verify it.
#
# FoundationStereo is not redistributed here. Its code and weights are under NVIDIA's license
# (FoundationStereo/LICENSE), which permits non-commercial use for research or evaluation
# purposes only.
# Later upstream commits change the inference code (e.g. cuDNN use in grid_sample), so the commit
# is pinned for the numbers to reproduce exactly.
#
# Exit status: 0 ok, 1 checkpoint missing, 2 checkpoint mismatch.
set -euo pipefail
cd "$(dirname "$0")"

FS_COMMIT="bcd07f953190b03a75d2dc08b2e379a3688df19e"
FS_DIR="${LWIR_FS_DIR:-FoundationStereo}"
CKPT_DIR="$FS_DIR/pretrained_models/23-51-11"
CFG_SHA256="a9d9dd2137c30edc2236194f62df14d222dad5fd3287a33c7540b543bb93853f"
PTH_SHA256="60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1"

# 1. code
if [ -z "${LWIR_FS_DIR:-}" ] && [ ! -d "$FS_DIR/core" ]; then
    git submodule update --init FoundationStereo
fi
if [ ! -d "$FS_DIR/core" ]; then
    echo "FoundationStereo not found at $FS_DIR" >&2
    exit 1
fi
head=$(git -C "$FS_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
if [ "$head" = "$FS_COMMIT" ]; then
    echo "FoundationStereo at ${FS_COMMIT:0:7} in $FS_DIR"
else
    echo "warning: FoundationStereo in $FS_DIR is at ${head:0:7}, not ${FS_COMMIT:0:7} (the paper's commit);"
    echo "         results can differ from the paper's numbers"
fi

# 2. checkpoint (placed by hand)
status=0
for f in "cfg.yaml $CFG_SHA256" "model_best_bp2.pth $PTH_SHA256"; do
    set -- $f
    if [ ! -f "$CKPT_DIR/$1" ]; then
        echo "missing  $CKPT_DIR/$1"
        status=1
    elif echo "$2  $CKPT_DIR/$1" | sha256sum --check --status; then
        echo "ok       $CKPT_DIR/$1"
    else
        echo "MISMATCH $CKPT_DIR/$1 is not the 23-51-11 checkpoint the paper used" >&2
        status=2
    fi
done
if [ "$status" -eq 1 ]; then
    echo
    echo "Download the folder 23-51-11 from the Model Weights section of $FS_DIR/readme.md,"
    echo "put it at $CKPT_DIR/ and run this script again."
fi
exit "$status"
