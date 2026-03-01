# 0. Prepare RePB path
export PYTHONPATH=.

# 1. Get arguments
type=${1:-RePB} # Static, InfoBatch, SeTa, RePB
ratio=${2:-0.6}
alpha=${3:-128} # local window size

# 2. Concatenate arguments
name=$type/pr$ratio
data=cifar100
model=resnet18
exp="results/$model/$data/${name}"

# 3. Run
CUDA_VISIBLE_DEVICES=3 \
python3 examples/cifar/main.py \
    --optimizer lars --max-lr 5.2 \
    --model $model \
    --save_path $exp \
    --data $data \
    --use_info_batch \
    --delta 1 \
    \
    --prune_type $type \
    --ratio $ratio \
    --alpha $alpha
