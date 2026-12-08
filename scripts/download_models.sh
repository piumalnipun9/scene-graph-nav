#!/usr/bin/env bash
# Models the pipeline loads. Hugging Face models download on first use; this fetches them ahead of time.
# DINOv3 is gated on Hugging Face: accept its licence on the model page and log in yourself before running this.
set -euo pipefail
MODELS=${MODELS:-$HOME/Piumal/models}
huggingface-cli download facebook/dinov3-vits16plus-pretrain-lvd1689m --local-dir "$MODELS/dinov3-vits16plus-pretrain-lvd1689m"
huggingface-cli download google/siglip-so400m-patch14-384
huggingface-cli download facebook/mask2former-swin-large-ade-panoptic     # segmentation backend "panoptic" only
# YOLOE-26 prompt-free weights and SAM2 hiera-large: paths in configs/perception.yaml
