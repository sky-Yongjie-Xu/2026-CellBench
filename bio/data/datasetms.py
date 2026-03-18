#!/usr/bin/env python3
# dataset.py
# 定义用于 MS 数据集的 PyTorch Dataset：读取 h5ad、划分 train/test 并在 __init__ 中完成所有预处理

import scanpy as sc
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.sparse import issparse
from sklearn.model_selection import train_test_split

class MSDataset(Dataset):
    def __init__(self,
                 h5ad_path: str,
                 split: str = 'train',      # 'train' 或 'test'
                 test_size: float = 0.2,
                 random_state: int = 42,
                 n_top_genes: int = 2000):
        """
        1) 读取完整的 AnnData 文件
        2) 确保 var 的 index 为 gene_name
        3) 从 obs 中提取 celltype 并编码为整数标签
        4) 按 split 划分 train/test
        5) 对子集执行 normalize -> log1p -> 筛选高变基因
        6) 将表达矩阵和标签转为 torch.Tensor
        """
        # 1. 读取 AnnData
        adata = sc.read_h5ad(h5ad_path)

        # 2. 确保基因名为索引
        if 'gene_name' in adata.var.columns:
            adata.var.set_index('gene_name', inplace=True)
        else:
            adata.var['gene_name'] = adata.var.index.astype(str)
            adata.var.set_index('gene_name', inplace=True)

        # 3. 提取并编码细胞类型标签
        label_col = 'Factor Value[inferred cell type - authors labels]'
        if label_col in adata.obs.columns:
            adata.obs['celltype'] = adata.obs[label_col].astype('category')
        elif 'celltype' in adata.obs.columns:
            adata.obs['celltype'] = adata.obs['celltype'].astype('category')
        else:
            raise KeyError(
                f"找不到细胞类型标签列，adata.obs.columns: {adata.obs.columns.values}"
            )
        adata.obs['celltype_id'] = adata.obs['celltype'].cat.codes

        # 4. 划分索引
        indices = np.arange(adata.n_obs)
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=adata.obs['celltype']
        )
        selected = train_idx if split == 'train' else test_idx
        ad = adata[selected].copy()

        # 5. 预处理：normalize -> log1p -> top HVG
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top_genes)
        ad = ad[:, ad.var.highly_variable]

        # 6. 转为 Tensor
        X = ad.X.toarray() if issparse(ad.X) else ad.X
        y = ad.obs['celltype_id'].values
        self.features = torch.from_numpy(X).float()
        self.labels   = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'label':    self.labels[idx]
        }

# 使用示例和数据格式检查
if __name__ == '__main__':
    # 先查看原始 AnnData 格式
    raw_adata = sc.read_h5ad('/root/commusim/benchmark/ms_uniformed.h5ad')
    print(f"Raw AnnData shape: {raw_adata.shape}")
    print(f"obs columns: {list(raw_adata.obs.columns)}")
    print(f"var columns: {list(raw_adata.var.columns)}")

    # 再构建 Dataset 并检查第一个 batch
    train_ds = MSDataset('/root/commusim/benchmark/ms_uniformed.h5ad', split='train')
    test_ds  = MSDataset('ms_uniformed.h5ad', split='test')

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)

    print(f"Train 样本数: {len(train_ds)}, Test 样本数: {len(test_ds)}")
    for X_batch, y_batch in train_loader:
        print(f"Batch X shape: {X_batch.shape}, Batch y shape: {y_batch.shape}")
        break
