export PYTHONPATH=$PYTHONPATH:/root/commusim/benchmark
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080


# CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task cluster --dataset_name pbmc12k &
# CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task cluster --dataset_name pbmc12k &

topk=1
data=pbmc12k
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

data=ms
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

topk=3
data=pbmc12k
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

data=ms
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

topk=5
data=pbmc12k
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

data=ms
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

topk=7
data=pbmc12k
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

data=ms
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

topk=9
data=pbmc12k
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 

data=ms
CUDA_VISIBLE_DEVICES=0 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 42 &
CUDA_VISIBLE_DEVICES=1 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 43 &
CUDA_VISIBLE_DEVICES=2 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 44 &
CUDA_VISIBLE_DEVICES=3 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 45 &
CUDA_VISIBLE_DEVICES=4 python bio/main.py --cfgs ./configs/scmulan.yaml --phase zero_shot --task annotation --dataset_name $data --topk $topk --seed 46 