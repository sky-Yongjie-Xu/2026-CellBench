#!/bin/bash

## 使用规范
# unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# source setup_env.sh
# wandb sweep xu_perturbation_vcc.yaml
# bash run_wandb_agent.sh YOUR_AGENT_ID '0,1,2,3,4,5,6,7'
# pkill -f "wandb agent"

# 设置PyTorch CUDA内存分配配置
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 设置Wandb API密钥和基础URL
 # export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
 # export WANDB_BASE_URL=http://www.zangzelin.fun:4080

export WANDB_ENTITY=zangzelin
# export WANDB_PROJECT=xyj_bench_embedding_extraction
# export WANDB_PROJECT=xyj_bench_clustering_final_update
# export WANDB_PROJECT=xyj_bench_annotation_adapter_finetuning_final_update_update
# export WANDB_PROJECT=xyj_bench_reconstruction_adapter_finetuning_final_update_update_hvg_top400_gene
# export WANDB_PROJECT=xyj_bench_perturbation_adapter_finetuning_final_update
export WANDB_PROJECT=xyj_bench_perturbation_adapter_finetuning_final_update_vcc
# export WANDB_PROJECT=xyj_bench_batch_correction

# 检查是否提供了至少2个参数
if [ "$#" -lt 2 ]; then
    echo "用法: $0 <代理ID> <GPU列表>"
    echo "示例: $0 AGENT_ID '0,1,2,3'"
    exit 1
fi  

AGENT_ID=$1
GPU_LIST=$2
PROCESSES_PER_GPU=1    # 每个GPU最多启动2个进程
CPUS_PER_PROCESS=4     # 每个进程绑定4个CPU核心
MEMORY_THRESHOLD=75    # 内存使用超过70%时暂停启动
GPU_MEM_THRESHOLD=75   # GPU显存使用超过80%时暂停启动
MAX_RETRIES=3          # 最大重试次数
RETRY_DELAY=60         # 重试延迟(秒)

# 将GPU列表按逗号分隔转换为数组
IFS=',' read -r -a ALL_GPUS <<< "$GPU_LIST"

# 计算总CPU需求
TOTAL_CPUS=$(( ${#ALL_GPUS[@]} * PROCESSES_PER_GPU * CPUS_PER_PROCESS ))

# 获取可用CPU数量
AVAILABLE_CPUS=$(nproc)

if [ $TOTAL_CPUS -gt $AVAILABLE_CPUS ]; then
    echo "警告: 请求的CPU数量($TOTAL_CPUS)超过系统可用CPU($AVAILABLE_CPUS)"
    echo "   将尝试继续运行，但可能会有性能影响"
fi

# 检查内存使用情况
check_memory_usage() {
    local total_memory=$(free -m | awk '/Mem:/ {print $2}')
    local used_memory=$(free -m | awk '/Mem:/ {print $3}')
    local memory_usage=$(( used_memory * 100 / total_memory ))
    echo $memory_usage
}

# 检查GPU显存使用情况
check_gpu_memory() {
    local gpu_id=$1
    local total_gpu_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $gpu_id)
    local used_gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu_id)
    local gpu_mem_usage=$(( used_gpu_mem * 100 / total_gpu_mem ))
    echo $gpu_mem_usage
}

# 检查GPU是否可用
is_gpu_available() {
    local gpu_id=$1
    local memory_usage=$(check_memory_usage)
    local gpu_mem_usage=$(check_gpu_memory $gpu_id)
    
    if [ $memory_usage -le $MEMORY_THRESHOLD ] && [ $gpu_mem_usage -le $GPU_MEM_THRESHOLD ]; then
        return 0  # 可用
    else
        return 1  # 不可用
    fi
}

# 查找下一个可用GPU
find_available_gpu() {
    local original_gpu=$1
    local retry_count=0
    
    while [ $retry_count -lt $MAX_RETRIES ]; do
        # 首先检查原始GPU
        if is_gpu_available $original_gpu; then
            echo $original_gpu
            return
        fi
        
        # 然后检查其他GPU
        for gpu_id in "${ALL_GPUS[@]}"; do
            if [ "$gpu_id" != "$original_gpu" ] && is_gpu_available $gpu_id; then
                echo "警告: GPU $original_gpu 资源紧张，自动切换到 GPU $gpu_id" >&2
                echo "  - GPU $original_gpu 显存使用: $(check_gpu_memory $original_gpu)%" >&2
                echo "  - GPU $gpu_id 显存使用: $(check_gpu_memory $gpu_id)%" >&2
                echo $gpu_id
                return
            fi
        done
        
        # 所有GPU都不可用，等待后重试
        echo "等待: 所有GPU资源紧张:" >&2
        echo "  - 内存使用: $(check_memory_usage)% (阈值: $MEMORY_THRESHOLD%)" >&2
        for gpu_id in "${ALL_GPUS[@]}"; do
            echo "  - GPU $gpu_id 显存使用: $(check_gpu_memory $gpu_id)% (阈值: $GPU_MEM_THRESHOLD%)" >&2
        done
        echo "  等待${RETRY_DELAY}秒后重试..." >&2
        sleep $RETRY_DELAY
        ((retry_count++))
    done
    
    echo "错误: 达到最大重试次数($MAX_RETRIES)，无法找到可用GPU" >&2
    exit 1
}

# 为每个GPU启动指定数量的进程
for GPU_ID in "${ALL_GPUS[@]}"
do
    for (( i=0; i<$PROCESSES_PER_GPU; i++ ))
    do
        # 查找可用GPU
        ACTIVE_GPU=$(find_available_gpu $GPU_ID)
        
        # 计算CPU分配 (轮询分配)
        CPU_START=$(( (ACTIVE_GPU * PROCESSES_PER_GPU + i) * CPUS_PER_PROCESS % AVAILABLE_CPUS ))
        CPU_END=$(( CPU_START + CPUS_PER_PROCESS - 1 ))
        
        echo "<><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>"
        echo "启动进程:"
        echo "  - 原定GPU: $GPU_ID"
        echo "  - 实际使用GPU: $ACTIVE_GPU"
        echo "  - 进程: $((i+1))/$PROCESSES_PER_GPU"
        echo "  - CPU范围: $CPU_START-$CPU_END"
        echo "  - 内存使用: $(check_memory_usage)%"
        echo "  - GPU显存使用: $(check_gpu_memory $ACTIVE_GPU)%"
        echo "<><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>"
        
        # 使用taskset指定CPU范围运行wandb代理
        CUDA_VISIBLE_DEVICES=$ACTIVE_GPU taskset -c $CPU_START-$CPU_END wandb agent $AGENT_ID &
        
        # 添加延迟以避免冲突
        sleep 60
    done
done

# 等待所有后台进程完成
wait