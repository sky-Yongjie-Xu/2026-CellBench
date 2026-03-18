import os
import scanpy as sc
import copy
import gc
import json

import random
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler, Subset
import pickle as pkl
from sklearn.model_selection import train_test_split, ShuffleSplit, StratifiedShuffleSplit, StratifiedKFold

import scanpy as sc, numpy as np, pandas as pd, anndata as ad
from scipy import sparse

from ..base_model import BaseModel
from ..package.scbert.performer_pytorch import PerformerLM

# Hyperparameters

SEED = 42
EPOCHS = 100
BATCH_SIZE = 3
GRADIENT_ACCUMULATION = 60
LEARNING_RATE = 1e-4
SEQ_LEN = 16906 + 1
VALIDATE_EVERY = 1

PATIENCE = 10
UNASSIGN_THRES = 0.0

CLASS = 5 + 2
POS_EMBED_USING = True

# model_name = args.model_name
# ckpt_dir = args.ckpt_dir

# calssifier head

class Identity(torch.nn.Module):
    def __init__(self, dropout = 0., h_dim = 100, out_dim = 10):
        super(Identity, self).__init__()
        self.conv1 = nn.Conv2d(1, 1, (1, 200))
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(in_features=SEQ_LEN, out_features=512, bias=True)
        self.act1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(in_features=512, out_features=h_dim, bias=True)
        self.act2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(in_features=h_dim, out_features=out_dim, bias=True)

    def forward(self, x):
        x = x[:,None,:,:]
        x = self.conv1(x)
        x = self.act(x)
        x = x.view(x.shape[0],-1)
        x = self.fc1(x)
        x = self.act1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.act2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


class SCDataset(Dataset):
    def __init__(self, data, label):
        super().__init__()
        self.data = data
        self.label = label

    def __getitem__(self, index):
        rand_start = random.randint(0, self.data.shape[0]-1)
        full_seq = self.data[rand_start].toarray()[0]
        full_seq[full_seq > (CLASS - 2)] = CLASS - 2
        full_seq = torch.from_numpy(full_seq).long()
        full_seq = torch.cat((full_seq, torch.tensor([0])))
        seq_label = self.label[rand_start]
        return full_seq, seq_label

    def __len__(self):
        return self.data.shape[0]

# Achieve your model here
class scBERT(BaseModel):
    
    def __init__(self, *args, **kargs):
        super(scBERT, self).__init__(*args, **kargs)
        """
            Name: CellPLM: Pre-training of Cell Language Model Beyond Single Cells
            Paper:
            Github: https://github.com/OmicsML/CellPLM
        """

    def build_network(self, model_cfg):
        model = PerformerLM(
            num_tokens = CLASS,
            dim = 200,
            depth = 6,
            max_seq_len = SEQ_LEN,
            heads = 10,
            local_attn_heads = 0,
            g2v_position_emb = POS_EMBED_USING
        )
        path = "../data_zoo/scBERT/ckpt/panglao_pretrain.pth"
        ckpt = torch.load(path)
        model.load_state_dict(ckpt['model_state_dict'])
        for param in model.parameters():
            param.requires_grad = False
        for param in model.norm.parameters():
            param.requires_grad = True
        for param in model.performer.net.layers[-2].parameters():
            param.requires_grad = True
        model.to_out = Identity(dropout=0., h_dim=128, out_dim=18)
        # model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        self.model = model
        return

    def get_loader(self, data_cfg, train=True):

        adata_train, adata_valid, adata_test  = self.read_adata(data_cfg["dataset_name"])

        _, label_train = np.unique(np.array(adata_train.obs['celltype']), return_inverse=True)  
        label_train = torch.from_numpy(label_train)

        _, label_valid = np.unique(np.array(adata_valid.obs['celltype']), return_inverse=True)
        label_valid = torch.from_numpy(label_valid)

        _, label_test = np.unique(np.array(adata_test.obs['celltype']), return_inverse=True)
        label_test = torch.from_numpy(label_test)
        # def process(adata):
        #     panglao = sc.read_h5ad('/root/commusim/benchmark/bio/modeling/package/scbert/panglao_10000.h5ad')
        #     # data = sc.read_h5ad('./data/your_raw_data.h5ad')
        #     counts = sparse.lil_matrix((adata.X.shape[0],panglao.X.shape[1]),dtype=np.float32)
        #     ref = panglao.var_names.tolist()
        #     obj = adata.var_names.tolist()
        #     import pdb; pdb.set_trace()

        #     for i in range(len(ref)):
        #         if ref[i] in obj:
        #             loc = obj.index(ref[i])
        #             counts[:,i] = adata.X[:,loc]

        #     counts = counts.tocsr()
        #     new = ad.AnnData(X=counts)
        #     new.var_names = ref
        #     new.obs_names = adata.obs_names
        #     new.obs = adata.obs
        #     new.uns = panglao.uns
        #     import pdb; pdb.set_trace()

        #     # sc.pp.filter_cells(new, min_genes=200)
        #     # sc.pp.normalize_total(new, target_sum=1e4)
        #     # sc.pp.log1p(new, base=2)
        #     return new
        def process(adata):
            # 加载参考数据集
            panglao = sc.read_h5ad('/root/commusim/benchmark/bio/modeling/package/scbert/panglao_10000.h5ad')
            
            # 构建 adata 基因到索引的映射
            gene_to_idx = {gene: idx for idx, gene in enumerate(adata.var_names)}
            # 收集所有存在于 adata 中的 panglao 基因及其索引
            matched_indices = []
            matched_gene_order = []

            for gene in panglao.var_names:
                if gene in gene_to_idx:
                    matched_gene_order.append(gene)
                    matched_indices.append(gene_to_idx[gene])
                
            X_subset = adata[:, matched_indices].X  # 返回 csr_matrix 或 ndarray
            # 创建一个空的稀疏矩阵，大小为 (adata.X.shape[0], panglao.X.shape[1])
            counts = sparse.lil_matrix((adata.X.shape[0], panglao.X.shape[1]), dtype=np.float32)
            # 构建：panglao 基因位置 -> 在 X_subset 中的位置
            pos_map = {gene: i for i, gene in enumerate(matched_gene_order)}
            target_cols = []
            source_cols = []

            for i, gene in enumerate(panglao.var_names):
                if gene in pos_map:
                    target_cols.append(i)
                    source_cols.append(pos_map[gene])
            # import pdb; pdb.set_trace()
            # 批量赋值（高效操作）
            counts[:, target_cols] = X_subset[:, source_cols]
            # 将 lil_matrix 转换为 csr_matrix 以提高后续操作的效率
            counts = counts.tocsr()
            
            # 创建新的 AnnData 对象
            # 构造新的 AnnData
            new = ad.AnnData(
                X=counts,
                obs=adata.obs.copy(),
                var=panglao.var.copy(),   # 可选：保留 panglao.var 元数据
                uns=panglao.uns.copy()
            )
            # import pdb; pdb.set_trace()
            return new
        adata_train = process(adata_train)
        print("adata_train shape:", adata_train.shape)
        adata_valid = process(adata_valid)
        print("adata_valid shape:", adata_valid.shape)
        adata_test = process(adata_test)
        print("adata_test shape:", adata_test.shape)
        data_train = adata_train.X
        adata_valid = adata_valid.X
        adata_test = adata_test.X
        train_dataset = SCDataset(adata_train, label_train)
        valid_dataset = SCDataset(adata_valid, label_valid)
        test_dataset = SCDataset(adata_test, label_test)

        train_sampler = RandomSampler(train_dataset)
        val_sampler = RandomSampler(valid_dataset)
        test_sampler = RandomSampler(test_dataset)

        self.train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)
        self.valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, sampler=val_sampler)
        self.test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, sampler=test_sampler)

    def inputs_pretreament(self, adata):
        
        return 

    def forward(self, data_batch):
        data = data_batch[0]
        label = data_batch[1]
        # import pdb; pdb.set_trace()
        logit = self.model(data)
        x = self.model(data,True) 
        # import pdb; pdb.set_trace()
        embedding = x[:,-1,:]
        
        return logit, label, embedding 

if __name__ == "__main__":
    import yaml
    def load_config(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    config = load_config("/benchmark/configs/langcell.yaml")

    model = LangCell(config, True)
    model.zero_shot()
    # python -m bio.modeling.model.langcell
    # at root path: /benchmark



# Epoch 10, Loss: 0.2671, Accuracy: 90.71%██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3592/3592 [2:18:37<00:00,  1.48s/it]
# 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 10/10 [24:44:37<00:00, 8907.79s/it]