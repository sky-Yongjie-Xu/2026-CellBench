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

# 获取项目运行数据
runs = api.runs("xyj_bench_perturbation_adapter_finetuning_final_update_vcc")

# 提取三个VCC指标数据：DES, MAE, PDS，严格排除包含任何NaN值的运行
data = []
skipped_runs = 0
valid_runs = 0

print("开始处理运行数据，排除包含NaN值的运行...")
print("基于VCC指标计算：DES, MAE, PDS")

for i, run in enumerate(runs):
    summary = run.summary._json_dict
    
    # 提取三个VCC指标：DES, MAE, PDS
    des = summary.get("DES")
    mae = summary.get("MAE")
    pds = summary.get("PDS")
    
    # 严格检查三个VCC指标是否都有效（不包含NaN）
    def is_nan_value(value):
        """检查值是否为NaN或无效值"""
        if value is None:
            return True
        if isinstance(value, str):
            if value.upper() in ['NAN', 'NAN', 'NULL', 'NONE', '']:
                return True
            try:
                float_val = float(value)
                return np.isnan(float_val)
            except (ValueError, TypeError):
                return True
        else:
            try:
                return pd.isna(value) or np.isnan(value)
            except (TypeError, ValueError):
                return True
    
    # 检查三个VCC指标中是否有任何一个为NaN
    vcc_metrics = [des, mae, pds]
    metric_names = ['DES', 'MAE', 'PDS']
    
    has_nan = False
    nan_metrics = []
    
    for j, metric in enumerate(vcc_metrics):
        if is_nan_value(metric):
            has_nan = True
            nan_metrics.append(metric_names[j])
    
    # 如果有任何一个VCC指标为NaN，跳过这个运行
    if has_nan:
        skipped_runs += 1
        print(f"跳过运行 {i+1}: {run.name} - 包含NaN的VCC指标: {', '.join(nan_metrics)}")
        continue
    
    # 所有VCC指标都有效，添加到数据中
    valid_runs += 1
    data.append({
        "name": run.name,
        "DES": float(des),
        "MAE": float(mae),
        "PDS": float(pds)
    })

print(f"\n=== VCC指标数据处理总结 ===")
print(f"总运行数: {len(runs)}")
print(f"有效运行数量: {valid_runs}")
print(f"跳过运行数量: {skipped_runs} (包含NaN值)")
print(f"有效数据比例: {valid_runs/len(runs)*100:.1f}%")

if len(data) == 0:
    print("错误: 没有找到任何有效的VCC指标运行数据！程序退出。")
    exit()

# 创建DataFrame
df = pd.DataFrame(data)

# 改进的名称解析函数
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
    
    # 参数部分（top数）
    top = remaining_parts[0] if len(remaining_parts) > 0 else None
    # 种子部分
    seed = remaining_parts[1] if len(remaining_parts) > 1 else None
    
    return dataset, method, top, seed

# 应用解析函数
parsed_data = df['name'].apply(parse_run_name)
df[['dataset', 'method', 'top', 'seed']] = pd.DataFrame(parsed_data.tolist(), index=df.index)

# 替换PCA_model为PCA
df['method'] = df['method'].replace('PCA_model', 'PCA')

# 预设方法顺序
method_order = ['PCA', 'UMAP', 'scVI', 'Geneformer', 'CellPLM', 'scMulan', 'scGPT', 'LangCell', 'scFoundation']

# 预设top顺序（top1, top3, top5, top7, top9）
top_order = ['top1', 'top3', 'top5', 'top7', 'top9']

# 转换为分类变量确保正确排序
df['method'] = pd.Categorical(df['method'], categories=method_order, ordered=True)
df['top'] = pd.Categorical(df['top'], categories=top_order, ordered=True)

# 数据质量验证
print(f"\n=== VCC指标数据质量验证 ===")
print(f"最终数据框形状: {df.shape}")

# 按数据集、方法、top分组计算VCC指标统计量
print("\n=== 开始计算VCC指标统计量 ===")
grouped = df.groupby(['dataset', 'method', 'top'])

# 计算VCC指标的均值和标准差
stats = []
for (dataset, method, top), group in grouped:
    if len(group) == 0:
        continue
        
    stat_entry = {
        'dataset': dataset,
        'method': method,
        'top': top,
        'n_seeds': len(group)
    }
    
    # 为每个VCC指标计算均值±标准差
    vcc_metrics = ['DES', 'MAE', 'PDS']
    for metric in vcc_metrics:
        mean_val = group[metric].mean()
        std_val = group[metric].std()
        stat_entry[f'{metric}_mean'] = mean_val
        stat_entry[f'{metric}_std'] = std_val
        stat_entry[f'{metric}_mean±std'] = f"{mean_val:.4f}±{std_val:.4f}"
    
    stats.append(stat_entry)

# 创建统计结果表格
stats_df = pd.DataFrame(stats)

# 确保数据按正确顺序排序
df = df.sort_values(['dataset', 'method', 'top'])
if len(stats_df) > 0:
    stats_df = stats_df.sort_values(['dataset', 'method', 'top'])

# ==================== 按照图片中的文件结构创建目录 ====================
# 创建主输出目录
output_dir = Path("output/perturbation_vcc")
output_dir.mkdir(parents=True, exist_ok=True)

# 创建子目录结构（与图片完全一致）
by_method_dir = output_dir / "by_method"
by_top_dir = output_dir / "by_top"
by_method_dir.mkdir(exist_ok=True)
by_top_dir.mkdir(exist_ok=True)

# 在by_top目录下创建top1到top9子目录
for top in top_order:
    top_subdir = by_top_dir / top
    top_subdir.mkdir(parents=True, exist_ok=True)

# 保存数据文件
df.to_csv(output_dir / "perturbation_vcc_raw_results.csv", index=False)
if len(stats_df) > 0:
    stats_df.to_csv(output_dir / "perturbation_vcc_stats.csv", index=False)

print(f"\n数据导出成功！")
print(f"文件结构已创建到: {output_dir}/")
print(f"包含子目录: by_method/, by_top/ (by_top下包含top1-top9子目录)")

# ==================== 可视化部分 ====================
# 设置绘图风格
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['figure.facecolor'] = 'white'

# 使用配色方案
custom_palette = sns.husl_palette(n_colors=len(method_order), s=0.9)
method_colors = dict(zip(method_order, custom_palette))

# VCC指标列表
vcc_metrics = ['DES', 'MAE', 'PDS']

def save_plot(fig, filename, subdir=None):
    """保存图表到指定目录"""
    if subdir:
        save_path = output_dir / subdir / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)  # 确保子目录存在
    else:
        save_path = output_dir / filename
    
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"已保存: {save_path}")

# 1. 按方法分类的图表保存到 by_method 目录
print(f"\n=== 生成按方法分类的图表 ===")
datasets = df['dataset'].unique()
dataset_palette = sns.husl_palette(n_colors=len(datasets), s=0.8)
dataset_colors = dict(zip(datasets, dataset_palette))

if len(stats_df) > 0:
    for method in method_order:
        method_data = stats_df[stats_df['method'] == method]
        
        if method_data.empty:
            continue
            
        for metric in vcc_metrics:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            for dataset in datasets:
                dataset_data = method_data[method_data['dataset'] == dataset]
                if not dataset_data.empty:
                    dataset_data = dataset_data.sort_values('top')
                    x_positions = range(len(dataset_data))
                    
                    ax.plot(x_positions, dataset_data[f'{metric}_mean'], 
                           color=dataset_colors[dataset],
                           marker='o', linewidth=2, markersize=8, label=dataset)
                    
                    ax.fill_between(x_positions,
                                  dataset_data[f'{metric}_mean'] - dataset_data[f'{metric}_std'],
                                  dataset_data[f'{metric}_mean'] + dataset_data[f'{metric}_std'],
                                  color=dataset_colors[dataset], alpha=0.2)
            
            ax.set_title(f'{method} - {metric} Performance', size=14)
            ax.set_xlabel('Top Configuration', fontsize=12)
            ax.set_ylabel(metric, fontsize=12)
            ax.set_xticks(range(len(top_order)))
            ax.set_xticklabels(top_order)
            ax.legend(title='Dataset', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"{method}_{metric}_by_top.png"
            save_plot(fig, filename, "by_method")

# 2. 按top分类的图表保存到 by_top/topX 目录
print(f"\n=== 生成按top分类的图表 ===")
for top in top_order:
    top_data = df[df['top'] == top]
    
    if len(top_data) == 0:
        print(f"跳过 {top} - 无数据")
        continue
        
    for metric in vcc_metrics:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        sns.boxplot(data=top_data, x='dataset', y=metric, hue='method',
                   palette=method_colors, width=0.8, linewidth=1.5, ax=ax)
        
        sns.stripplot(data=top_data, x='dataset', y=metric, hue='method',
                     palette=method_colors, dodge=True, edgecolor='black', size=5, ax=ax)
        
        ax.set_title(f'{metric} Distribution ({top})', pad=15, fontsize=14)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:len(method_order)], labels[:len(method_order)],
                 title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 保存到 by_top/topX 目录下
        filename = f"perturbation_vcc_{metric}_boxplot_{top}.png"
        save_plot(fig, filename, f"by_top/{top}")

# 3. 生成雷达图（保存在主目录，与图片一致）
print(f"\n=== 生成雷达图 ===")
def plot_radar_charts():
    if len(stats_df) == 0:
        return
        
    for top in top_order:
        top_data = stats_df[stats_df['top'] == top]
        
        if top_data.empty:
            continue
            
        # 计算每个方法的平均性能
        avg_performance = []
        for method in method_order:
            method_data = top_data[top_data['method'] == method]
            if not method_data.empty:
                des_mean = method_data['DES_mean'].mean()
                mae_mean = -method_data['MAE_mean'].mean()  # MAE越小越好，取负值
                pds_mean = method_data['PDS_mean'].mean()
                avg_performance.append([des_mean, mae_mean, pds_mean])
            else:
                avg_performance.append([0, 0, 0])
        
        avg_performance = np.array(avg_performance)
        
        # 归一化数据
        normalized_data = []
        for i in range(len(vcc_metrics)):
            col_data = avg_performance[:, i]
            if col_data.max() - col_data.min() > 0:
                normalized_col = (col_data - col_data.min()) / (col_data.max() - col_data.min())
            else:
                normalized_col = np.ones_like(col_data) * 0.5
            normalized_data.append(normalized_col)
        
        normalized_data = np.array(normalized_data).T
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        angles = np.linspace(0, 2*np.pi, len(vcc_metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        vcc_display_names = ['DES\n(Higher better)', 'Negative MAE\n(Lower better)', 'PDS\n(Higher better)']
        
        for i, method in enumerate(method_order):
            values = normalized_data[i].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=method, color=method_colors[method])
            ax.fill(angles, values, alpha=0.1, color=method_colors[method])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(vcc_display_names)
        ax.set_title(f'perturbation_vcc Performance Radar Chart ({top})\n(Higher values indicate better performance)', pad=20)
        ax.legend(bbox_to_anchor=(1.3, 1), loc='upper left')
        plt.tight_layout()
        
        # 使用与图片中完全一致的文件名，保存在主目录
        filename = f"perturbation_vcc_performance_radar_chart_{top}.png"
        save_plot(fig, filename)

plot_radar_charts()

print(f"\n=== 分析完成 ===")
print(f"文件结构已创建到: {output_dir}/")
print(f"目录结构（与图片完全一致）:")
print(f"output/")
print(f"└── perturbation_vcc/")
print(f"    ├── by_method/")
print(f"    │   ├── PCA_DES_by_top.png")
print(f"    │   ├── PCA_MAE_by_top.png")
print(f"    │   └── ... (其他方法图表)")
print(f"    ├── by_top/")
print(f"    │   ├── top1/")
print(f"    │   │   ├── perturbation_vcc_DES_boxplot_top1.png")
print(f"    │   │   ├── perturbation_vcc_MAE_boxplot_top1.png")
print(f"    │   │   └── perturbation_vcc_PDS_boxplot_top1.png")
print(f"    │   ├── top3/")
print(f"    │   ├── top5/")
print(f"    │   ├── top7/")
print(f"    │   └── top9/")
print(f"    ├── perturbation_vcc_performance_radar_chart_top1.png")
print(f"    ├── perturbation_vcc_performance_radar_chart_top3.png")
print(f"    ├── perturbation_vcc_performance_radar_chart_top5.png")
print(f"    ├── perturbation_vcc_performance_radar_chart_top7.png")
print(f"    ├── perturbation_vcc_performance_radar_chart_top9.png")
print(f"    ├── perturbation_vcc_raw_results.csv")
print(f"    └── perturbation_vcc_stats.csv")
print(f"\n基于VCC指标(DES, MAE, PDS)的扰动分析已完成！")