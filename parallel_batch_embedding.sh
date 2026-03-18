#!/bin/bash
# 并行提取其他模型在 Batch Effect 数据集上的 Embedding
# 一次最多运行 4 个任务

# 设置环境变量
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export WANDB_MODE=offline

# 取消代理设置，避免网络连接问题
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset all_proxy
unset ALL_PROXY

# 限制每个进程使用的 CPU 核心数
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

# 设置参数
seed=${1:-41}  # 默认随机种子
max_parallel=4  # 最大并行数

# 定义所有模型配置文件（除了 nicheformer）
MODELS=(
   # "pca"
  #  "umap"
  #  "scvi"
  #  "geneformer"
  #  "langcell"
   # "scfoundation"
   # "cellplm"
  #  "scgpt"
   # "scmulan"
   "nicheformer"
)

# 定义 4 个 Batch Effect 数据集
BATCH_DATASETS=(
    "immune"
 #   "hPancreas"
  #  "cortex"
   # "ms"
   # "liver"
  #  "Zheng68k"
  #  "lung"
  #  "covid"
   # "pbmc12k"
 #   "uc_epi"
)

# GPU 列表（假设有 4 个 GPU，可根据实际情况修改）
GPUS=(0 1 2 3)

echo "=========================================="
echo "并行提取其他模型在 Batch Effect 数据集上的 Embedding"
echo "模型数量: ${#MODELS[@]}"
echo "数据集数量: ${#BATCH_DATASETS[@]}"
echo "总任务数: $((${#MODELS[@]} * ${#BATCH_DATASETS[@]}))"
echo "最大并行数: $max_parallel"
echo "随机种子: $seed"
echo "=========================================="
echo ""

# 创建日志目录
log_dir="logs/batch_embedding_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"

# 任务函数
run_task() {
    local model=$1
    local dataset=$2
    local gpu=$3
    local task_id=$4
    local total=$5
    
    local log_file="$log_dir/${model}_${dataset}.log"
    
    echo "[$task_id/$total] 开始: 模型=$model, 数据集=$dataset, GPU=$gpu" | tee -a "$log_file"
    
    # 在任务开始前尝试清理 GPU 缓存
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    
    CUDA_VISIBLE_DEVICES=$gpu python main.py \
        --cfgs ./configs/${model}.yaml \
        --task clustering \
        --dataset_name $dataset \
        --seed $seed \
        --gpu $gpu >> "$log_file" 2>&1
    
    local exit_code=$?
    
    # 任务完成后清理 GPU 缓存
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    
    if [ $exit_code -eq 0 ]; then
        echo "[$task_id/$total] ✓ 完成: 模型=$model, 数据集=$dataset" | tee -a "$log_file"
    else
        echo "[$task_id/$total] ✗ 失败: 模型=$model, 数据集=$dataset (退出码: $exit_code)" | tee -a "$log_file"
    fi
    
    return $exit_code
}

# 导出函数和变量供后台任务使用
export -f run_task
export log_dir
export seed

# 记录开始时间
start_time=$(date +%s)

# 生成所有任务列表
task_list=()
for model in "${MODELS[@]}"; do
    for dataset in "${BATCH_DATASETS[@]}"; do
        task_list+=("$model:$dataset")
    done
done

total_tasks=${#task_list[@]}
completed=0
failed=0

# 并行执行任务
echo "开始并行执行任务..."
echo ""

# 任务索引
task_idx=0

# 使用后台任务和等待机制实现并行控制
running_jobs=0

# 追踪每个 GPU 上运行的任务数
declare -A gpu_tasks
for g in "${GPUS[@]}"; do
    gpu_tasks[$g]=0
done

for task in "${task_list[@]}"; do
    # 解析任务
    model="${task%%:*}"
    dataset="${task##*:}"
    task_idx=$((task_idx + 1))
    
    # 选择任务数最少的 GPU
    min_tasks=999999
    selected_gpu=${GPUS[0]}
    for g in "${GPUS[@]}"; do
        if [ ${gpu_tasks[$g]} -lt $min_tasks ]; then
            min_tasks=${gpu_tasks[$g]}
            selected_gpu=$g
        fi
    done
    gpu=$selected_gpu
    gpu_tasks[$gpu]=$((gpu_tasks[$gpu] + 1))
    
    # 如果达到最大并行数，等待任意一个任务完成
    while [ $running_jobs -ge $max_parallel ]; do
        wait -n  # 等待任意一个后台任务完成
        exit_code=$?
        running_jobs=$((running_jobs - 1))
        completed=$((completed + 1))
        
        if [ $exit_code -ne 0 ]; then
            failed=$((failed + 1))
        fi
        
        # 注意：这里无法精确追踪哪个 GPU 的任务完成了
        # 但总体上会平衡 GPU 使用
    done
    
    # 启动新任务
    run_task "$model" "$dataset" "$gpu" "$task_idx" "$total_tasks" &
    running_jobs=$((running_jobs + 1))
    
    echo "  → GPU $gpu (当前该 GPU 分配了 ${gpu_tasks[$gpu]} 个任务)"
    
    # 短暂延迟，避免同时启动太多任务
    sleep 0.5
done

# 等待所有剩余任务完成
echo ""
echo "等待剩余任务完成..."
while [ $running_jobs -gt 0 ]; do
    wait -n
    exit_code=$?
    running_jobs=$((running_jobs - 1))
    completed=$((completed + 1))
    
    if [ $exit_code -ne 0 ]; then
        failed=$((failed + 1))
    fi
done

# 记录结束时间并计算耗时
end_time=$(date +%s)
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))
seconds=$((duration % 60))

echo ""
echo "=========================================="
echo "所有任务执行完成！"
echo "总任务数: $total_tasks"
echo "成功: $((completed - failed))"
echo "失败: $failed"
echo "总耗时: ${hours}小时 ${minutes}分钟 ${seconds}秒"
echo "日志目录: $log_dir"
echo "=========================================="

# 显示失败的任务
if [ $failed -gt 0 ]; then
    echo ""
    echo "失败的任务："
    grep "✗ 失败" "$log_dir"/*.log | sed 's/.*\[/\[/'
fi

