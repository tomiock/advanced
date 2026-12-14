#!/bin/bash
# Rebuilds the env and third-party code from scratch. Already done once on cudahpc51.
set -euo pipefail
ROOT=/data/151-2/users/tockier/advanced
ENV=/data/151-2/users/tockier/envs/advanced
source /data/151-1/users/tockier/conda_install/etc/profile.d/conda.sh
conda create -y -p $ENV python=3.12 pip
source "$(dirname "$0")/env.sh"
python -m pip install --no-cache-dir torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install --no-cache-dir transformers==5.27.1 timm==1.0.32 einops scipy pycocotools cityscapesscripts wandb lightning==2.6.6 torchmetrics==1.9.0 \
    matplotlib scikit-learn sentencepiece protobuf open_clip_torch ninja "setuptools<81" wheel shapely h5py opencv-python-headless
mkdir -p $ROOT/third_party && cd $ROOT/third_party
git clone https://github.com/facebookresearch/detectron2 && git -C detectron2 checkout 120de07ce38535a4ad7de8b0d88112a6d4f693c5
git clone https://github.com/facebookresearch/Mask2Former && git -C Mask2Former checkout 9b0651c6c1d5b3af2e6da0589b719c514ec0d69a
export TORCH_CUDA_ARCH_LIST="8.9;12.0" MAX_JOBS=32   # L40S; Blackwell
python -m pip install --no-cache-dir --no-build-isolation -e detectron2
cd Mask2Former/mask2former/modeling/pixel_decoder/ops
sed -i 's/AT_DISPATCH_FLOATING_TYPES(value\.type()/AT_DISPATCH_FLOATING_TYPES(value.scalar_type()/' src/cuda/ms_deform_attn_cuda.cu
python -m pip install --no-cache-dir --no-build-isolation .
