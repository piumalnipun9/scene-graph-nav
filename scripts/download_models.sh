#!/usr/bin/env bash
# Models the pipeline loads. Hugging Face models download on first use; this fetches them ahead of time.
# DINOv3 is gated on Hugging Face: accept its licence on the model page and log in yourself before running this.
set -euo pipefail
MODELS=${MODELS:-models}
huggingface-cli download facebook/dinov3-vits16plus-pretrain-lvd1689m --local-dir "$MODELS/dinov3-vits16plus-pretrain-lvd1689m"
huggingface-cli download google/siglip-so400m-patch14-384
huggingface-cli download facebook/mask2former-swin-large-ade-panoptic     # segmentation backend "panoptic" only
[ -d "$MODELS/SmolDAM" ] || git clone https://github.com/piumalnipun9/SmolDAM "$MODELS/SmolDAM"     # naming stage (weights download on first use)
if [ ! -e "$MODELS/relate3d_head.pt" ]; then                                 # relations stage
    huggingface-cli download piumalnipun/RelateAnything3D heads/ra3d_stage2_3d.pt --local-dir "$MODELS/RelateAnything3D"
    ln -s RelateAnything3D/heads/ra3d_stage2_3d.pt "$MODELS/relate3d_head.pt"
fi
# By hand, into $MODELS: yoloe-26l-seg-pf.pt (YOLOE-26 prompt-free), sam2_hiera_large.pt and a checkout of SAM 2 as
# segment-anything-2 (backend "yoloe_sam2" only)
