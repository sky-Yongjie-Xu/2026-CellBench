import pandas as pd
import wandb
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap

# 设置环境变量
os.environ['WANDB_API_KEY'] = "local-04561b3685afca039aca56f554efe6a008118c01"
os.environ['WANDB_BASE_URL'] = "http://www.zangzelin.fun:4080"

# 初始化API
api = wandb.Api()

# 获取项目运行数据
runs = api.runs("xyj_bench_clustering_final_update")

# 提取五个聚类指标数据
data = []
for run in runs:
    summary = run.summary._json_dict
    data.append({
        "name": run.name,
        "AvgBio": summary.get("AvgBio"),
        "acc": summary.get("acc"),
        "ari": summary.get("ari"),
        "asw": summary.get("asw"),
        "nmi": summary.get("nmi")
    })

# 创建DataFrame
df = pd.DataFrame(data)

# 解析名称列获取实验信息 - 改进版，正确处理复合方法名
def parse_run_name(name):
    parts = name.split('_')
    # 前两部分是数据集和方法
    dataset = parts[0]
    
    # 方法可能包含下划线（如PCA_model），所以需要特殊处理
    if len(parts) > 2 and parts[1] == 'PCA' and parts[2] == 'model':
        method = 'PCA_model'
        remaining_parts = parts[3:]
    else:
        method = parts[1]
        remaining_parts = parts[2:]
    
    # 参数部分
    params = remaining_parts[0] if len(remaining_parts) > 0 else None
    # 种子部分
    seed = remaining_parts[1] if len(remaining_parts) > 1 else None
    
    return dataset, method, params, seed

# 应用解析函数
parsed_data = df['name'].apply(parse_run_name)
df[['dataset', 'method', 'params', 'seed']] = pd.DataFrame(parsed_data.tolist(), index=df.index)

# 替换PCA_model为PCA
df['method'] = df['method'].replace('PCA_model', 'PCA')

# 重新排列列顺序
df = df[['dataset', 'method', 'params', 'seed', 'AvgBio', 'acc', 'ari', 'asw', 'nmi']]

# 定义数据集顺序
dataset_order = ['pbmc12k', 'hPancreas', 'cortex', 'ms', 'liver', 'Zheng68k', 'lung', 'covid', 'immune']
df['dataset'] = pd.Categorical(df['dataset'], categories=dataset_order, ordered=True)

# 定义方法顺序
method_order = ['PCA', 'UMAP', 'scVI', 'Geneformer', 'CellPLM', 'scMulan', 'scGPT', 'LangCell', 'scFoundation']
df['method'] = pd.Categorical(df['method'], categories=method_order, ordered=True)

df = df.sort_values(['dataset', 'method'])

# 保存原始数据
os.makedirs("output", exist_ok=True)
df.to_csv("output/xyj_bench_clustering_results.csv", index=False)

print("数据导出成功！")

# 数据可视化部分
def save_plot(fig, filename):
    """保存图表到output文件夹"""
    os.makedirs("output/clustering", exist_ok=True)
    fig.savefig(f"output/clustering/{filename}", bbox_inches='tight', dpi=300)
    plt.close(fig)

# 设置全局样式
sns.set_theme(style="whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

# 创建自定义颜色映射
custom_palette = sns.husl_palette(n_colors=len(method_order), s=0.9)
method_colors = dict(zip(method_order, custom_palette))

# 为每个指标创建分组柱状图
metrics = ['AvgBio', 'acc', 'ari', 'asw', 'nmi']

for metric in metrics:
    # 优化图形尺寸
    fig, ax = plt.subplots(figsize=(14, 6))  # 增加宽度以适应更多柱子
    
    # 准备数据
    pivot_df = df.pivot_table(index='dataset', columns='method', values=metric)
    pivot_df = pivot_df.reindex(dataset_order)
    pivot_df = pivot_df[method_order]
    
    n_methods = len(method_order)
    n_datasets = len(dataset_order)
    bar_width = 0.8 / n_methods  # 调整柱子宽度
    
    # 计算每个数据集的柱子位置
    x_positions = np.arange(n_datasets)
    
    # 绘制柱状图
    for i, method in enumerate(method_order):
        if method in pivot_df.columns:
            # 关键修正：计算每个方法在每个数据集内的偏移位置
            offset = (i - n_methods/2 + 0.5) * bar_width
            positions = x_positions + offset
            
            ax.bar(positions, pivot_df[method].values, 
                   width=bar_width, 
                   color=method_colors[method],
                   label=method)
    
    # 设置图表标题和标签
    ax.set_title(f'{metric} Comparison Across Methods and Datasets', 
                fontsize=14, pad=15)
    ax.set_xlabel('Dataset', fontsize=11)
    ax.set_ylabel(metric, fontsize=11)
    
    # 关键修正：正确设置x轴刻度和标签位置
    # x轴刻度应该位于每个数据集的中心（即x_positions）
    ax.set_xticks(x_positions)
    ax.set_xticklabels(dataset_order, ha='center', fontsize=10)
    
    # 设置x轴范围，确保所有柱子都可见且居中
    ax.set_xlim(-0.5, n_datasets - 0.5)
    
    # 设置y轴范围，根据数据动态调整
    y_min = df[metric].min() * 0.9 if df[metric].min() > 0 else 0
    y_max = df[metric].max() * 1.1
    ax.set_ylim(y_min, y_max)
    
    # 优化图例
    ax.legend(title='Method', 
              loc='upper right',
              frameon=True,
              edgecolor='black',
              fontsize=9,
              title_fontsize=10)
    
    # 优化布局
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # 为旋转的标签留出空间
    
    save_plot(fig, f"{metric}_comparison.png")
    print(f"{metric} 图表已生成，数据集标签已正确居中")

# 创建综合雷达图
def plot_combined_radar_chart(df):
    metrics = ['AvgBio', 'acc', 'ari', 'asw', 'nmi']
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)
    
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    
    for method in method_order:
        if method in df['method'].unique():
            method_df = df[df['method'] == method]
            avg_values = method_df[metrics].mean().values
            values = np.concatenate((avg_values, [avg_values[0]]))
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                    label=method, 
                    color=method_colors[method])
            ax.fill(angles, values, alpha=0.1, color=method_colors[method])
    
    plt.title('Comparison of Method Performance Across Metrics', 
              size=14, pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0),
               frameon=True, edgecolor='black', fontsize=9)
    
    plt.tight_layout()
    save_plot(fig, "combined_radar_chart.png")

plot_combined_radar_chart(df)

print("\n所有图表已重新生成，数据集标签现在正确位于每组柱子中间！")