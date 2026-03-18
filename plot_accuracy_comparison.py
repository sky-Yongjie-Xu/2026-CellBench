import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# 设置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读取CSV文件
df = pd.read_csv('/usr/data/yongjie/output/xyj_bench_annotation_adapter_finetuning_stats.csv')

# 解析acc_mean±std列，提取均值和标准差
def parse_mean_std(value):
    parts = str(value).split('±')
    mean = float(parts[0])
    std = float(parts[1]) if len(parts) > 1 else 0.0
    return mean, std

df[['acc_mean', 'acc_std']] = df['acc_mean±std'].apply(lambda x: pd.Series(parse_mean_std(x)))

# 将shot值转换为数值
shot_mapping = {'top1': 1, 'top3': 3, 'top5': 5, 'top7': 7, 'top9': 9}
df['shot_num'] = df['shot'].map(shot_mapping)

# 将准确率转换为百分比
df['acc_mean_pct'] = df['acc_mean'] * 100
df['acc_std_pct'] = df['acc_std'] * 100

# 定义数据集顺序（按照示例图的顺序）
datasets_order = ['liver', 'cortex', 'lung', 'pbmc12k', 'Zheng68k', 'ms', 'hPancreas', 'covid']
datasets_labels = ['Liver', 'Cortex', 'Lung', 'PBMC12k', 'Zheng68k', 'MS', 'hPancreas', 'Covid']

# 定义模型顺序和样式
models_order = ['PCA', 'UMAP', 'scVI', 'scGPT', 'CellPLM', 'Geneformer', 'LangCell', 'scMulan', 'scFoundation']
colors = {
    'PCA': '#2ca02c',           # 绿色
    'UMAP': '#1f77b4',          # 浅蓝色
    'scVI': '#0d47a1',          # 深蓝色
    'scGPT': '#9467bd',         # 紫色
    'CellPLM': '#ff7f0e',       # 橙色
    'Geneformer': '#d62728',     # 红色
    'LangCell': '#e377c2',       # 粉色
    'scMulan': '#8c564b',        # 棕色
    'scFoundation': '#ff69b4'    # 浅粉色
}
markers = {
    'PCA': 'o',          # 圆形
    'UMAP': 's',         # 方形
    'scVI': '^',         # 三角形
    'scGPT': 'D',        # 菱形
    'CellPLM': 'v',      # 倒三角
    'Geneformer': 's',   # 方形带十字
    'LangCell': '*',     # 星形
    'scMulan': 'x',      # 十字
    'scFoundation': '*'  # 填充星形
}
marker_sizes = {
    'PCA': 6,
    'UMAP': 6,
    'scVI': 7,
    'scGPT': 6,
    'CellPLM': 6,
    'Geneformer': 7,
    'LangCell': 7,
    'scMulan': 7,
    'scFoundation': 8
}

# 定义每个数据集的Y轴范围（根据数据范围自动调整）
def get_ylim(dataset_name, df_subset):
    acc_max = df_subset['acc_mean_pct'].max() + df_subset['acc_std_pct'].max()
    acc_min = max(0, df_subset['acc_mean_pct'].min() - df_subset['acc_std_pct'].max())
    # 添加一些边距
    acc_max = min(100, acc_max * 1.1)
    acc_min = max(0, acc_min * 0.9)
    return (acc_min, acc_max)

# 创建图形
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
fig.suptitle('Model Performance Comparison Across Datasets', fontsize=16, fontweight='bold', y=0.995)

axes_flat = axes.flatten()

# 为每个数据集绘制子图
for idx, (dataset, dataset_label) in enumerate(zip(datasets_order, datasets_labels)):
    ax = axes_flat[idx]
    
    # 获取该数据集的数据
    df_dataset = df[df['dataset'] == dataset].copy()
    
    # 获取Y轴范围
    ylim = get_ylim(dataset, df_dataset)
    
    # 为每个模型绘制折线
    for model in models_order:
        df_model = df_dataset[df_dataset['method'] == model]
        if len(df_model) == 0:
            continue
        
        # 按shot数排序
        df_model = df_model.sort_values('shot_num')
        
        x = df_model['shot_num'].values
        y = df_model['acc_mean_pct'].values
        yerr = df_model['acc_std_pct'].values
        
        # 绘制置信区间（半透明阴影）
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.2, color=colors[model])
        
        # 绘制折线和标记点
        marker_style = markers[model]
        marker_size = marker_sizes[model]
        if model == 'Geneformer':
            # Geneformer使用方形带十字的特殊标记
            ax.plot(x, y, color=colors[model], marker='s', markersize=marker_size-1, 
                   linestyle='-', linewidth=2, label=model, markeredgewidth=1.5, 
                   markeredgecolor=colors[model], markerfacecolor='white')
            # 添加十字
            ax.plot(x, y, color=colors[model], marker='+', markersize=marker_size, 
                   linestyle='None', markeredgewidth=1.5)
        elif model == 'scFoundation':
            # scFoundation使用填充星形
            ax.plot(x, y, color=colors[model], marker='*', markersize=marker_size, 
                   linestyle='-', linewidth=2, label=model, markerfacecolor=colors[model],
                   markeredgecolor='white', markeredgewidth=0.5)
        else:
            ax.plot(x, y, color=colors[model], marker=marker_style, markersize=marker_size,
                   linestyle='-', linewidth=2, label=model, markeredgewidth=1.5,
                   markerfacecolor=colors[model] if marker_style == '*' else 'white',
                   markeredgecolor=colors[model])
    
    # 设置坐标轴
    ax.set_xlabel('shot', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title(dataset_label, fontsize=12, fontweight='bold')
    ax.set_xlim(0.5, 9.5)
    ax.set_xticks([1, 3, 5, 7, 9])
    ax.set_ylim(ylim[0], ylim[1])
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    ax.set_axisbelow(True)

# 创建共享图例
handles, labels = axes_flat[0].get_legend_handles_labels()
# 根据模型顺序重新排列图例
handles_dict = dict(zip(labels, handles))
ordered_handles = [handles_dict[model] for model in models_order if model in handles_dict]
ordered_labels = [model for model in models_order if model in handles_dict]

fig.legend(ordered_handles, ordered_labels, loc='upper center', ncol=9, 
          fontsize=9, frameon=True, fancybox=True, shadow=True, 
          bbox_to_anchor=(0.5, 0.98))

plt.tight_layout(rect=[0, 0, 1, 0.94])  # 为图例留出空间

# 保存图片
output_path = '/usr/data/yongjie/output/accuracy_comparison_plot.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"图片已保存至: {output_path}")

plt.show()

