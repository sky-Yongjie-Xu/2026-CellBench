export PYTHONPATH=$PYTHONPATH:.
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
export TRANSFORMERS_DEFAULT_CACHE="./hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"

data=$1
seed=$2
topk=$3
gpu_id=$(( seed - 42 ))

CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scvi.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/pca.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/umap.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed

# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/cellplm.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/langcell.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/geneformer.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scgpt.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scfoundation.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed $seed

# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/cellplm.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/langcell.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/geneformer.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scgpt.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scfoundation.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed
# CUDA_VISIBLE_DEVICES=$gpu_id python bio/main.py --cfgs ./configs/scmulan.yaml --phase few_shot --task annotation --dataset_name $data --topk $topk --seed $seed

# CUDA_VISIBLE_DEVICES=5 python bio/main.py --cfgs ./configs/pca.yaml --phase zero_shot --task annotation --dataset_name covid --topk 1 --seed 42
