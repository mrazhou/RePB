#!/bin/bash
# conda activate <your_env>
# cd <path_to_Vim>/vim;

# 0. Prepare RePB path
export PYTHONPATH=.

type=${1:-RePB} # Static, InfoBatch, SeTa, RePB
model=${2:-resnet18}
ratio=${3:-0.6}
alpha=${4:-128} # local window size

dataset=IMNET

name="./results/$model/$dataset/pr$ratio"

CUDA_VISIBLE_DEVICES=4 \
python -m torch.distributed.launch --nproc_per_node=1 \
    --use_env examples/imagenet/main.py \
    --model $model \
    --batch-size 128 \
    --drop-path 0.0 \
    --weight-decay 0.1 \
    --num_workers 8 \
    --data-path /data/zhou/datasets/imagenet/ \
    --no_amp \
    --epochs 300 \
    --delta 1 \
    \
    --data-set $dataset \
    --output_dir $name \
    \
    --prune_type $type \
    --prune_ratio $ratio \
    --alpha $alpha