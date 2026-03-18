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
runs = api.runs("xyj_bench_reconstruction_adapter_finetuning_final_update_update_hvg_top400_gene")

# 提取四个评估指标数据，严格排除包含任何NaN值的运行
data = []
skipped_runs = 0
valid_runs = 0

print("开始处理运行数据，排除包含NaN值的运行...")

for i, run in enumerate(runs):
    summary = run.summary._json_dict
    
    # 提取四个关键指标
    mse_expr = summary.get("MSE_expr")
    pearson_expr = summary.get("Pearson_expr")
    sign_agree = summary.get("Sign_agree")
    spearman_expr = summary.get("Spearman_expr")
    
    # 严格检查四个指标是否都有效（不包含NaN）
    def is_nan_value(value):
        """检查值是否为NaN或无效值"""
        if value is None:
            return True
        if isinstance(value, str):
            # 处理字符串类型的NaN
            if value.upper() in ['NAN', 'NAN', 'NULL', 'NONE', '']:
                return True
            try:
                # 尝试转换为数字后检查
                float_val = float(value)
                return np.isnan(float_val)
            except (ValueError, TypeError):
                return True
        else:
            # 处理数值类型的NaN
            try:
                return pd.isna(value) or np.isnan(value)
            except (TypeError, ValueError):
                return True
    
    # 检查四个指标中是否有任何一个为NaN
    metrics = [mse_expr, pearson_expr, sign_agree, spearman_expr]
    metric_names = ['MSE_expr', 'Pearson_expr', 'Sign_agree', 'Spearman_expr']
    
    has_nan = False
    nan_metrics = []
    
    for j, metric in enumerate(metrics):
        if is_nan_value(metric):
            has_nan = True
            nan_metrics.append(metric_names[j])
    
    # 如果有任何一个指标为NaN，跳过这个运行
    if has_nan:
        skipped_runs += 1
        print(f"跳过运行 {i+1}: {run.name} - 包含NaN的指标: {', '.join(nan_metrics)}")
        print(f"  详细值: MSE={mse_expr}, Pearson={pearson_expr}, Sign={sign_agree}, Spearman={spearman_expr}")
        continue
    
    # 所有指标都有效，添加到数据中
    valid_runs += 1
    data.append({
        "name": run.name,
        "MSE_expr": float(mse_expr),
        "Pearson_expr": float(pearson_expr),
        "Sign_agree": float(sign_agree),
        "Spearman_expr": float(spearman_expr)
    })

print(f"\n=== 数据处理总结 ===")
print(f"总运行数: {len(runs)}")
print(f"有效运行数量: {valid_runs}")
print(f"跳过运行数量: {skipped_runs} (包含NaN值)")
print(f"有效数据比例: {valid_runs/len(runs)*100:.1f}%")

if len(data) == 0:
    print("错误: 没有找到任何有效的运行数据！程序退出。")
    exit()

# 创建DataFrame
df = pd.DataFrame(data)

# 改进的名称解析函数 - 与聚类任务保持一致，特殊处理PCA_model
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

# 替换PCA_model为PCA（与聚类任务保持一致）
df['method'] = df['method'].replace('PCA_model', 'PCA')

# 定义数据集、方法和top顺序
dataset_order = ['pbmc12k', 'hPancreas', 'cortex', 'ms', 'liver', 'Zheng68k', 'lung', 'covid', 'immune']
method_order = ['PCA', 'UMAP', 'scVI', 'Geneformer', 'CellPLM', 'scMulan', 'scGPT', 'LangCell', 'scFoundation']
top_order = ['top100', 'top300', 'top500', 'top700', 'top900']

# 转换为分类变量确保正确排序
df['dataset'] = pd.Categorical(df['dataset'], categories=dataset_order, ordered=True)
df['method'] = pd.Categorical(df['method'], categories=method_order, ordered=True)
df['top'] = pd.Categorical(df['top'], categories=top_order, ordered=True)

# 数据质量验证
print(f"\n=== 数据质量验证 ===")
print(f"最终数据框形状: {df.shape}")
print(f"各列缺失值统计:")
missing_stats = df.isnull().sum()
print(missing_stats)

# 检查PCA方法是否存在
pca_data = df[df['method'] == 'PCA']
print(f"\nPCA方法数据量: {len(pca_data)}")
if len(pca_data) > 0:
    print("PCA方法的数据集分布:")
    print(pca_data['dataset'].value_counts().sort_index())
    print("PCA方法的top分布:")
    print(pca_data['top'].value_counts().sort_index())

# 按数据集、方法、top数分组计算统计量
print("\n=== 开始计算统计量 ===")
grouped = df.groupby(['dataset', 'method', 'top'])

# 计算均值和标准差
stats = []
for (dataset, method, top), group in grouped:
    if len(group) == 0:
        continue
        
    stats.append({
        'dataset': dataset,
        'method': method,
        'top': top,
        'MSE_expr_mean±std': f"{group['MSE_expr'].mean():.4f}±{group['MSE_expr'].std():.4f}",
        'Pearson_expr_mean±std': f"{group['Pearson_expr'].mean():.4f}±{group['Pearson_expr'].std():.4f}",
        'Sign_agree_mean±std': f"{group['Sign_agree'].mean():.4f}±{group['Sign_agree'].std():.4f}",
        'Spearman_expr_mean±std': f"{group['Spearman_expr'].mean():.4f}±{group['Spearman_expr'].std():.4f}",
        'n_seeds': len(group)
    })

# 创建统计结果表格
stats_df = pd.DataFrame(stats)

# 确保数据按正确顺序排序
df = df.sort_values(['dataset', 'method', 'top'])
if len(stats_df) > 0:
    stats_df = stats_df.sort_values(['dataset', 'method', 'top'])

# 保存原始数据和统计结果
os.makedirs("output", exist_ok=True)
df.to_csv("output/xyj_bench_reconstruction_raw_results.csv", index=False)
if len(stats_df) > 0:
    stats_df.to_csv("output/xyj_bench_reconstruction_stats.csv", index=False)
else:
    print("警告: 没有有效的统计结果可保存")

print("\n数据导出成功！")
print("原始数据已保存到: output/xyj_bench_reconstruction_raw_results.csv")
if len(stats_df) > 0:
    print("统计结果已保存到: output/xyj_bench_reconstruction_stats.csv")
    print("\n统计结果预览:")
    print(stats_df.to_string(index=False, max_colwidth=20))
    
    # 检查PCA在统计结果中的存在
    pca_stats = stats_df[stats_df['method'] == 'PCA']
    print(f"\nPCA方法统计结果数量: {len(pca_stats)}")
    if len(pca_stats) > 0:
        print("PCA统计结果预览:")
        print(pca_stats.to_string(index=False, max_colwidth=20))
else:
    print("警告: 没有有效的统计结果")

# ==================== 可视化部分 ====================
# 设置全局绘图风格（与adapter fine-tuning保持一致）
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['figure.facecolor'] = 'white'

# 使用与adapter fine-tuning任务相同的配色方案
custom_palette = sns.husl_palette(n_colors=len(method_order), s=0.9)
method_colors = dict(zip(method_order, custom_palette))

# 创建可视化输出目录
os.makedirs("output/reconstruction", exist_ok=True)

def save_plot(fig, filename):
    """保存图表到output/reconstruction文件夹"""
    fig.savefig(f"output/reconstruction/{filename}", bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"图表已保存: output/reconstruction/{filename}")

# 为stats_df创建数值列（如果存在有效数据）
if len(stats_df) > 0:
    metrics = ['MSE_expr', 'Pearson_expr', 'Sign_agree', 'Spearman_expr']
    for metric in metrics:
        mean_values = []
        std_values = []
        for mean_std_str in stats_df[f'{metric}_mean±std']:
            mean_val, std_val = mean_std_str.split('±')
            mean_values.append(float(mean_val))
            std_values.append(float(std_val))
        
        stats_df[f'{metric}_mean'] = mean_values
        stats_df[f'{metric}_std'] = std_values

# 1. 按top数分类的箱线图展示方法性能分布
for top in top_order:
    # 为每个top创建单独的文件夹
    top_dir = os.path.join("output", "reconstruction", "by_top", top)
    os.makedirs(top_dir, exist_ok=True)
    
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # 筛选当前top的数据
        top_data = df[df['top'] == top]
        
        # 检查是否有数据
        if len(top_data) == 0:
            print(f"跳过 {top} 的 {metric} 箱线图 - 无数据")
            continue
            
        # 使用原始数据绘制箱线图
        sns.boxplot(data=top_data, x='dataset', y=metric, hue='method',
                   palette=method_colors, width=0.8, linewidth=1.5, ax=ax)
        
        # 添加数据点显示
        sns.stripplot(data=top_data, x='dataset', y=metric, hue='method',
                     palette=method_colors, dodge=True, edgecolor='black', size=5, ax=ax)
        
        ax.set_title(f'Reconstruction {metric} Distribution ({top})', pad=15)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        
        # 调整图例
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:len(method_order)], labels[:len(method_order)],
                 title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 保存到top对应的文件夹
        filename = f"reconstruction_{metric}_boxplot_{top}.png"
        fig.savefig(os.path.join(top_dir, filename), bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"图表已保存: {os.path.join(top_dir, filename)}")

# 2. 折线图展示不同top数的影响 - 按方法分开绘制
# 为数据集创建颜色映射
dataset_palette = sns.husl_palette(n_colors=len(dataset_order), s=0.8)
dataset_colors = dict(zip(dataset_order, dataset_palette))

for method in method_order:
    # 为每个方法创建单独的文件夹
    method_dir = os.path.join("output", "reconstruction", "by_method", method)
    os.makedirs(method_dir, exist_ok=True)
    
    # 对每个指标绘制单独的折线图
    for metric in metrics:
        # 检查stats_df是否有数据
        if len(stats_df) == 0:
            print(f"跳过 {method} 的 {metric} 折线图 - 无统计数据")
            continue
            
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 筛选当前方法的数据
        method_data = stats_df[stats_df['method'] == method]
        
        if not method_data.empty:
            # 对每个数据集绘制线条
            for dataset in dataset_order:
                dataset_data = method_data[method_data['dataset'] == dataset]
                if not dataset_data.empty:
                    # 确保数据已按top顺序排序
                    dataset_data = dataset_data.sort_values('top')
                    
                    # 获取x轴位置
                    x_positions = range(len(dataset_data))
                    
                    ax.plot(x_positions, dataset_data[f'{metric}_mean'], 
                           color=dataset_colors[dataset],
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
        
        # 设置标题和标签
        metric_display_name = metric.replace('_', ' ').title()
        ax.set_title(f'{method} - {metric_display_name} Performance Across Datasets', size=14)
        ax.set_xlabel('Top Configuration', fontsize=12)
        ax.set_ylabel(metric_display_name, fontsize=12)
        
        # 设置x轴标签为top配置
        ax.set_xticks(range(len(top_order)))
        ax.set_xticklabels(top_order)
        
        # 添加图例
        ax.legend(title='Dataset', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存到方法对应的文件夹
        filename = f"{method}_{metric}_by_top.png"
        fig.savefig(os.path.join(method_dir, filename), bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"图表已保存: {os.path.join(method_dir, filename)}")

# 3. 雷达图展示方法综合性能（按top分类）
def plot_radar_chart_by_top():
    for top in top_order:
        # 筛选当前top的数据
        top_data = stats_df[stats_df['top'] == top]
        
        # 计算每个方法的平均性能
        avg_performance = []
        for method in method_order:
            method_data = top_data[top_data['method'] == method]
            if not method_data.empty:
                # 对于MSE，我们希望值越小越好，所以取负值
                mse_mean = -method_data['MSE_expr_mean'].mean()  # 取负值，使得越大越好
                pearson_mean = method_data['Pearson_expr_mean'].mean()
                sign_agree_mean = method_data['Sign_agree_mean'].mean()
                spearman_mean = method_data['Spearman_expr_mean'].mean()
                avg_performance.append([mse_mean, pearson_mean, sign_agree_mean, spearman_mean])
            else:
                avg_performance.append([0, 0, 0, 0])
        
        avg_performance = np.array(avg_performance)
        
        # 归一化数据
        normalized_data = []
        for i in range(len(metrics)):
            col_data = avg_performance[:, i]
            if col_data.max() - col_data.min() > 0:
                normalized_col = (col_data - col_data.min()) / (col_data.max() - col_data.min())
            else:
                normalized_col = np.ones_like(col_data) * 0.5  # 如果所有值相同，设为0.5
            normalized_data.append(normalized_col)
        
        normalized_data = np.array(normalized_data).T
        
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
        
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        # 使用有意义的指标名称
        metric_names = ['Negative MSE\n(Lower is better)', 
                       'Pearson Correlation\n(Higher is better)',
                       'Sign Agreement\n(Higher is better)',
                       'Spearman Correlation\n(Higher is better)']
        
        for i, method in enumerate(method_order):
            values = normalized_data[i].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=method, color=method_colors[method])
            ax.fill(angles, values, alpha=0.1, color=method_colors[method])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_names)
        ax.set_title(f'Reconstruction Normalized Performance Radar Chart ({top})\n(Higher values indicate better performance)', pad=20)
        ax.legend(bbox_to_anchor=(1.4, 1), loc='upper left')
        plt.tight_layout()
        
        save_plot(fig, f"reconstruction_performance_radar_chart_{top}.png")

if len(stats_df) > 0:
    plot_radar_chart_by_top()

print("\n所有可视化图表已生成并保存到output/reconstruction目录!")