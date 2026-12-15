source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate $HOME/envs/advanced
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DETECTRON2_DATASETS=$HOME/data
export HF_HOME=$HOME/data/hf_cache
export TORCH_HOME=$HOME/data/torch_cache
export PYTHONPATH=$HOME/advanced:$HOME/third_party/Mask2Former:${PYTHONPATH:-}
