import pandas as pd
import wandb
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置环境变量
os.environ['WANDB_API_KEY'] = "local-04561b3685afca039aca56f554efe6a008118c01"
os.environ['WANDB_BASE_URL'] = "http://www.zangzelin.fun:4080"

# 初始化API
api = wandb.Api()

# 获取adapter fine-tuning项目运行数据
runs = api.runs("xyj_bench_annotation_adapter_finetuning_final_update_update")

# 提取四个评估指标数据
data = []
for run in runs:
    summary = run.summary._json_dict
    data.append({
        "name": run.name,
        "acc": summary.get("acc"),
        "f1_m": summary.get("f1_m"),
        "precision_marco": summary.get("precision_marco"),
        "recall_marco": summary.get("recall_marco")
    })

# 创建DataFrame
df = pd.DataFrame(data)

# 改进的名称解析函数，正确处理PCA_model
def parse_run_name(name):
    parts = name.split('_')
    dataset = parts[0]
    
    # 特殊处理PCA_model情况
    if len(parts) > 2 and parts[1] == 'PCA' and parts[2] == 'model':
        method = 'PCA_model'
        remaining_parts = parts[3:]
    else:
        method = parts[1]
        remaining_parts = parts[2:]
    
    # 处理shot和seed
    shot = remaining_parts[0] if len(remaining_parts) > 0 else None
    seed = remaining_parts[1] if len(remaining_parts) > 1 else None
    
    return dataset, method, shot, seed

# 应用解析函数
parsed_data = df['name'].apply(parse_run_name)
df[['dataset', 'method', 'shot', 'seed']] = pd.DataFrame(parsed_data.tolist(), index=df.index)

# 统一替换PCA_model为PCA
df['method'] = df['method'].replace('PCA_model', 'PCA')

# 定义数据集和方法顺序
dataset_order = ['pbmc12k', 'hPancreas', 'cortex', 'ms', 'liver', 'Zheng68k', 'lung', 'covid', 'immune']
method_order = ['PCA', 'UMAP', 'scVI', 'Geneformer', 'CellPLM', 'scMulan', 'scGPT', 'LangCell', 'scFoundation']
shot_order = ['top1', 'top3', 'top5', 'top7', 'top9']

# 转换为分类变量确保正确排序
df['dataset'] = pd.Categorical(df['dataset'], categories=dataset_order, ordered=True)
df['method'] = pd.Categorical(df['method'], categories=method_order, ordered=True)
df['shot'] = pd.Categorical(df['shot'], categories=shot_order, ordered=True)

# 按数据集、方法、shot数分组计算统计量
grouped = df.groupby(['dataset', 'method', 'shot'])

# 计算均值和标准差
stats = []
for (dataset, method, shot), group in grouped:
    stats.append({
        'dataset': dataset,
        'method': method,
        'shot': shot,
        'acc_mean±std': f"{group['acc'].mean():.4f}±{group['acc'].std():.4f}",
        'f1_m_mean±std': f"{group['f1_m'].mean():.4f}±{group['f1_m'].std():.4f}",
        'precision_marco_mean±std': f"{group['precision_marco'].mean():.4f}±{group['precision_marco'].std():.4f}",
        'recall_marco_mean±std': f"{group['recall_marco'].mean():.4f}±{group['recall_marco'].std():.4f}",
        'n_seeds': len(group)
    })

# 创建统计结果表格
stats_df = pd.DataFrame(stats)

# 确保数据按正确顺序排序
df = df.sort_values(['dataset', 'method', 'shot'])
stats_df = stats_df.sort_values(['dataset', 'method', 'shot'])

# 保存原始数据和统计结果
os.makedirs("output", exist_ok=True)
df.to_csv("output/xyj_bench_annotation_adapter_finetuning_raw_results.csv", index=False)
stats_df.to_csv("output/xyj_bench_annotation_adapter_finetuning_stats.csv", index=False)

print("数据导出成功！")
print("\n原始数据已保存到: output/xyj_bench_annotation_adapter_finetuning_raw_results.csv")
print("统计结果已保存到: output/xyj_bench_annotation_adapter_finetuning_stats.csv")
print("\n统计结果预览:")
print(stats_df.to_string(index=False, max_colwidth=20))

# ==================== 可视化部分 ====================
# 设置全局绘图风格
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['figure.facecolor'] = 'white'

# 使用与clustering任务相同的配色方案
custom_palette = sns.husl_palette(n_colors=len(method_order), s=0.9)
method_colors = dict(zip(method_order, custom_palette))

# 创建可视化输出目录
os.makedirs("output/annotation_adapter_finetuning", exist_ok=True)

def save_plot(fig, filename):
    """保存图表到output/annotation_adapter_finetuning文件夹"""
    fig.savefig(f"output/annotation_adapter_finetuning/{filename}", bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"图表已保存: output/annotation_adapter_finetuning/{filename}")

# 为stats_df创建数值列
metrics = ['acc', 'f1_m', 'precision_marco', 'recall_marco']
for metric in metrics:
    mean_values = []
    std_values = []
    for mean_std_str in stats_df[f'{metric}_mean±std']:
        mean_val, std_val = mean_std_str.split('±')
        mean_values.append(float(mean_val))
        std_values.append(float(std_val))
    stats_df[f'{metric}_mean'] = mean_values
    stats_df[f'{metric}_std'] = std_values

# 1. 按shot数分类的箱线图展示方法性能分布
for shot in shot_order:
    # 为每个shot创建单独的文件夹
    shot_dir = os.path.join("output", "annotation_adapter_finetuning", "by_shot", shot)
    os.makedirs(shot_dir, exist_ok=True)
    
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # 筛选当前shot的数据
        shot_data = df[df['shot'] == shot]
        
        # 使用原始数据绘制箱线图
        sns.boxplot(data=shot_data, x='dataset', y=metric, hue='method',
                   palette=method_colors, width=0.8, linewidth=1.5, ax=ax)
        
        # 添加数据点显示
        sns.stripplot(data=shot_data, x='dataset', y=metric, hue='method',
                     palette=method_colors, dodge=True, edgecolor='black', size=5, ax=ax)
        
        ax.set_title(f'Adapter Fine-tuning {metric} Distribution ({shot})', pad=15)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        
        # 调整图例
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:len(method_order)], labels[:len(method_order)],
                 title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        # 保存到shot对应的文件夹
        filename = f"adapter_finetuning_{metric}_boxplot_{shot}.png"
        fig.savefig(os.path.join(shot_dir, filename), bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"图表已保存: {os.path.join(shot_dir, filename)}")

# 2. 折线图展示不同shot数的影响 - 按方法分开绘制
# 为数据集创建颜色映射
dataset_palette = sns.husl_palette(n_colors=len(dataset_order), s=0.8)
dataset_colors = dict(zip(dataset_order, dataset_palette))

for method in method_order:
    # 为每个方法创建单独的文件夹
    method_dir = os.path.join("output", "annotation_adapter_finetuning", "by_method", method)
    os.makedirs(method_dir, exist_ok=True)
    
    # 对每个指标绘制单独的折线图
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 筛选当前方法的数据
        method_data = stats_df[stats_df['method'] == method]
        
        if not method_data.empty:
            # 对每个数据集绘制线条
            for dataset in dataset_order:
                dataset_data = method_data[method_data['dataset'] == dataset]
                if not dataset_data.empty:
                    # 确保数据已按shot顺序排序
                    dataset_data = dataset_data.sort_values('shot')
                    
                    # 获取x轴位置（0对应top1，1对应top5，2对应top10）
                    x_positions = range(len(dataset_data))
                    
                    ax.plot(x_positions, dataset_data[f'{metric}_mean'], 
                           color=dataset_colors[dataset],  # 为每个数据集分配颜色
                           marker='o',
                           linewidth=2,
                           markersize=8,
                           label=dataset)
                    
                    # 添加误差范围
                    ax.fill_between(x_positions,
                                  dataset_data[f'{metric}_mean'] - dataset_data[f'{metric}_std'],
                                  dataset_data[f'{metric}_mean'] + dataset_data[f'{metric}_std'],
                                  color=dataset_colors[dataset],
                                  alpha=0.2)
        
        ax.set_title(f'{method} - {metric} Performance Across Datasets', size=14)
        ax.set_xlabel('Shot Configuration', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        
        # 设置x轴标签为shot配置
        ax.set_xticks(range(len(shot_order)))
        ax.set_xticklabels(shot_order)
        
        # 添加图例
        ax.legend(title='Dataset', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存到方法对应的文件夹
        filename = f"{method}_{metric}_by_shot.png"
        fig.savefig(os.path.join(method_dir, filename), bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"图表已保存: {os.path.join(method_dir, filename)}")

# 3. 雷达图展示方法综合性能（按shot分类）
def plot_radar_chart_by_shot():
    for shot in shot_order:
        # 筛选当前shot的数据
        shot_data = stats_df[stats_df['shot'] == shot]
        
        # 计算每个方法的平均性能
        avg_performance = []
        for method in method_order:
            method_data = shot_data[shot_data['method'] == method]
            method_avg = [method_data[f'{metric}_mean'].mean() for metric in metrics]
            avg_performance.append(method_avg)
        
        avg_performance = np.array(avg_performance)
        
        # 归一化数据
        normalized_data = []
        for i in range(len(metrics)):
            col_data = avg_performance[:, i]
            normalized_col = (col_data - col_data.min()) / (col_data.max() - col_data.min())
            normalized_data.append(normalized_col)
        
        normalized_data = np.array(normalized_data).T
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        for i, method in enumerate(method_order):
            values = normalized_data[i].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=method, color=method_colors[method])
            ax.fill(angles, values, alpha=0.1, color=method_colors[method])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_title(f'Adapter Fine-tuning Normalized Performance Radar Chart ({shot})\n(Higher values indicate better performance)', pad=20)
        ax.legend(bbox_to_anchor=(1.3, 1), loc='upper left')
        plt.tight_layout()
        
        save_plot(fig, f"adapter_finetuning_performance_radar_chart_{shot}.png")

plot_radar_chart_by_shot()

print("\n所有可视化图表已生成并保存到output/annotation_adapter_finetuning目录!")
print(f"包含以下图表类型:")
print(f"1. 箱线图: 各指标在不同数据集和方法下的分布 (按shot分类，{len(metrics)*len(shot_order)}张)")
print(f"2. 折线图: 各指标随shot数变化趋势 (按方法分类，{len(metrics)*len(method_order)}张)")
print(f"3. 雷达图: 方法综合性能对比 (1张)")