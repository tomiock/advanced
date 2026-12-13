# source scripts/env.sh   (before running anything)
source /data/151-1/users/tockier/conda_install/etc/profile.d/conda.sh
conda activate /data/151-2/users/tockier/envs/advanced
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-13.0
export DETECTRON2_DATASETS=/data/151-2/users/tockier/advanced/data
export HF_HOME=$DETECTRON2_DATASETS/hf TORCH_HOME=$DETECTRON2_DATASETS/torch   # /data/151-1 is full
export PYTHONPATH=/data/151-2/users/tockier/advanced/advanced:/data/151-2/users/tockier/advanced/third_party/Mask2Former:$PYTHONPATH
