from scipy import cluster
import torch
import numpy as np
import os.path as osp
import os
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as tordata
import scanpy as sc
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler
from abc import ABCMeta
from abc import abstractmethod
from typing import Dict, Any, Optional, List, Tuple
import sys
import wandb
import anndata as ad
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, silhouette_score
from sklearn.metrics.cluster import normalized_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import kneighbors_graph
from torchmetrics.functional.classification import multiclass_f1_score, multiclass_accuracy, multiclass_precision, multiclass_recall 
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.cluster import *
import igraph as ig
import louvain  # from python-louvain package
import scib
import pandas as pd
from anndata import AnnData
from typing import Tuple
import scipy.sparse as sp
from .utils.utils import cluster_acc, build_tree, dendrogram_purity, leaf_purity
import pickle
import bio.data.dataset as Data_zoo
from .utils import get_attr_from, get_valid_args
from .task_head import Decoder
from gears import PertData, GEARS
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel
from .package.langcell.utils import BertModel as MedBertModel
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from itertools import chain
import harmonypy
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2
import warnings
warnings.filterwarnings('ignore')

__all__ = ['BaseModel']

def create_evaluation_adata(pert_indices, control_map, raw_exprs, pred_exprs, labels, cell_ids, conditions, controls):
    """创建用于评估的完整测试集adata"""
    
    # 获取测试集的所有细胞索引
    all_pert_indices = list(pert_indices)           # 测试扰动细胞
    all_control_indices = list(control_map.values()) # 匹配的control细胞  
    all_indices = np.unique(all_pert_indices + all_control_indices)  # 测试集所有细胞
    
    # 创建真实数据的测试集完整adata
    adata_real = ad.AnnData(X=raw_exprs[all_indices])  # 只包含测试集细胞！
    adata_real.obs['control'] = controls[all_indices]    # 标识control/扰动
    adata_real.obs['condition'] = conditions[all_indices]
    adata_real.obs['celltype'] = labels[all_indices]
    adata_real.obs['cell_id'] = cell_ids[all_indices]
    
    # 创建预测数据的测试集完整adata
    adata_pred = adata_real.copy()
    
    # 只替换测试集扰动细胞的表达量
    for i, orig_idx in enumerate(all_indices):
        if orig_idx in pert_indices:  # 如果是测试集的扰动细胞
            # 用模型预测值替换
            pred_idx = np.where(pert_indices == orig_idx)[0][0]
            adata_pred.X[i] = pred_exprs[pred_idx]
        # control细胞保持真实值
    
    return adata_pred, adata_real

def match_controls(pert_indices, all_control_indices, labels, conditions, match_by_celltype=True):
    """为扰动细胞匹配相同细胞类型的control细胞，并返回匹配关系字典"""
    pert_to_control = {}
    rng = np.random.RandomState(42)

    for i, pert_idx in enumerate(pert_indices):
        if match_by_celltype:
            celltype = labels[pert_idx]
            available_controls = [
                ctrl for ctrl in all_control_indices 
                if labels[ctrl] == celltype
            ]
        else:
            available_controls = all_control_indices
        
        if not available_controls:
            available_controls = all_control_indices
        
        matched_control = rng.choice(available_controls)
        pert_to_control[pert_idx] = matched_control
    
    return pert_to_control


def create_perturbation_adata(pert_indices, control_map, raw_exprs, cell_embs, labels, cell_ids, conditions, controls):
    """创建只包含扰动细胞的adata，control数据以数组形式存储在obsm中"""
    
    # 只包含扰动细胞
    adata_pert = ad.AnnData(X=raw_exprs[pert_indices])
    adata_pert.obsm['cell_emb'] = cell_embs[pert_indices]
    adata_pert.obs['label'] = labels[pert_indices]
    adata_pert.obs['cell_id'] = cell_ids[pert_indices]
    adata_pert.obs['condition'] = conditions[pert_indices]
    adata_pert.obs['control'] = controls[pert_indices]
    adata_pert.obs['original_index'] = pert_indices
    
    # 准备control数据的数组形式（而不是字典）
    n_pert = len(pert_indices)
    n_genes = raw_exprs.shape[1]
    emb_dim = cell_embs.shape[1]
    
    # 创建数组来存储匹配的control数据
    control_embs = np.zeros((n_pert, emb_dim))
    control_exprs = np.zeros((n_pert, n_genes))
    control_indices = np.zeros(n_pert, dtype=int)
    
    for i, pert_idx in enumerate(pert_indices):
        ctrl_idx = control_map[pert_idx]
        control_embs[i] = cell_embs[ctrl_idx]
        control_exprs[i] = raw_exprs[ctrl_idx]
        control_indices[i] = ctrl_idx
    
    # 以数组形式存储在obsm中
    adata_pert.obsm['control_embeddings'] = control_embs
    adata_pert.obsm['control_expression'] = control_exprs
    adata_pert.obsm['control_original_indices'] = control_indices.reshape(-1, 1)
    adata_pert.obsm['perturbation_matching'] = np.array([(pert_idx, control_map[pert_idx]) 
                                                        for pert_idx in pert_indices])
    
    return adata_pert


class PerturbationMatchingDataset(Dataset):
    def __init__(self, adata):
        self.adata = adata  # 这个adata只包含扰动细胞
        
        # 检查必要的obsm字段
        required_obsm = ['control_embeddings', 'control_expression', 'perturbation_matching']
        for key in required_obsm:
            if key not in adata.obsm:
                raise ValueError(f"adata.obsm中缺少必要的字段: {key}")
        
        # 准备扰动细胞数据
        self.pert_expr = torch.tensor(
            adata.X.toarray() if sp.issparse(adata.X) else adata.X, 
            dtype=torch.float32
        )
        self.pert_emb = torch.tensor(adata.obsm['cell_emb'], dtype=torch.float32)
        
        # 准备control数据（从obsm中获取数组）
        self.ctrl_emb = torch.tensor(adata.obsm['control_embeddings'], dtype=torch.float32)
        self.ctrl_expr = torch.tensor(adata.obsm['control_expression'], dtype=torch.float32)
        
        # 编码扰动条件
        if "pert_id" not in adata.obs.columns:
            encoder = LabelEncoder()
            adata.obs["pert_id"] = encoder.fit_transform(adata.obs["condition"])
        self.pert_ids = torch.tensor(adata.obs["pert_id"].values).long()

    def __len__(self):
        return len(self.adata)  # 只有扰动细胞的数量

    def __getitem__(self, idx):
        # 直接通过索引获取对应的control数据
        ctrl_emb = self.ctrl_emb[idx]
        ctrl_expr = self.ctrl_expr[idx]
        pert_emb = self.pert_emb[idx]
        pert_expr = self.pert_expr[idx]
        pert_id = self.pert_ids[idx]
        
        return (ctrl_emb, pert_emb, pert_id, pert_expr, ctrl_expr)


def collate_fn(batch):
    ctrl_emb   = torch.stack([b[0] for b in batch])
    pert_emb   = torch.stack([b[1] for b in batch])
    pert_id    = torch.stack([b[2] for b in batch])
    pert_expr  = torch.stack([b[3] for b in batch])
    ctrl_expr  = torch.stack([b[4] for b in batch])
    return ctrl_emb, pert_emb, pert_id, pert_expr, ctrl_expr



class MetaModel(metaclass=ABCMeta):
    """The necessary functions for the base model.

    This class defines the necessary functions for the base model, in the base model, we have implemented them.
    """
    @abstractmethod
    def get_loader(self, data_cfg):
        """Based on the given data_cfg, we get the data loader."""
        raise NotImplementedError

    @abstractmethod
    def build_network(self, model_cfg):
        """Build your network here."""
        raise NotImplementedError

    @abstractmethod
    def save_ckpt(self, iteration):
        """Save the checkpoint, including model parameter, optimizer and scheduler."""
        raise NotImplementedError

    @abstractmethod
    def resume_ckpt(self, restore_hint):
        """Resume the model from the checkpoint, including model parameter, optimizer and scheduler."""
        raise NotImplementedError

    @abstractmethod
    def inputs_pretreament(self, inputs):
        """Transform the input data based on transform setting."""
        raise NotImplementedError


class CorrectionMetrics:
    
    def __init__(self, random_seed=42, percent_extract=0.8, n_iterations=20):
        """
        初始化批次校正指标计算器
        
        参数:
            random_seed: 随机种子
            percent_extract: ASW计算时的采样比例
            n_iterations: ASW计算时的采样迭代次数
        """
        self.random_seed = random_seed
        self.percent_extract = percent_extract
        self.n_iterations = n_iterations
        
        # 设置所有随机种子
        np.random.seed(random_seed)
        random.seed(random_seed)
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
        
        # 创建固定的随机状态生成器
        self.np_rng = np.random.RandomState(random_seed)
        self.random_state = random_seed
    
    def _reset_seed(self):
        """重置随机种子以确保可重复性"""
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
    
    def compute_asw(self, embedding, batch_labels, cell_type_labels, distance='P'):
        """计算ASW（轮廓系数）指标 - 修复随机性版本"""
        # 重置随机种子
        self._reset_seed()
        
        n_cells = embedding.shape[0]
        
        asw_fscores = []
        asw_batch_norms = []
        asw_celltype_norms = []
        
        # 为每次迭代创建固定的随机序列
        iteration_seeds = [self.random_seed + i * 1000 for i in range(self.n_iterations)]
        
        for iter_idx in range(self.n_iterations):
            # 为每次迭代设置特定的随机种子
            iter_seed = iteration_seeds[iter_idx]
            iter_rng = np.random.RandomState(iter_seed)
            
            sample_size = int(n_cells * self.percent_extract)
            indices = iter_rng.choice(n_cells, size=sample_size, replace=False)
            
            embedding_sample = embedding[indices]
            batch_labels_sample = batch_labels[indices]
            cell_type_labels_sample = cell_type_labels[indices]
            
            asw_batch = silhouette_score(embedding_sample, batch_labels_sample, metric='euclidean')
            asw_celltype = silhouette_score(embedding_sample, cell_type_labels_sample, metric='euclidean')
            
            min_val = -1
            max_val = 1
            asw_batch_norm = (asw_batch - min_val) / (max_val - min_val)
            asw_celltype_norm = (asw_celltype - min_val) / (max_val - min_val)
            
            fscore_asw = (2 * (1 - asw_batch_norm) * asw_celltype_norm) / \
                        (1 - asw_batch_norm + asw_celltype_norm + 1e-10)
            
            asw_batch_norms.append(asw_batch_norm)
            asw_celltype_norms.append(asw_celltype_norm)
            asw_fscores.append(fscore_asw)
        
        return {
            "ASW_celltype_norm": np.mean(asw_celltype_norms),
            "1-ASW_batch_norm": 1 - np.mean(asw_batch_norms)
        }
    
    def compute_lisi(self, embedding, batch_labels, cell_type_labels, k=None, distance='P'):
        """计算LISI指标 - 修复随机性版本"""
        # 重置随机种子
        self._reset_seed()
        
        n_cells = embedding.shape[0]
        
        max_cells_for_lisi = 20000
        if n_cells > max_cells_for_lisi:
            # 使用实例的随机状态生成器
            indices = self.np_rng.choice(n_cells, size=max_cells_for_lisi, replace=False)
            embedding = embedding[indices]
            batch_labels = batch_labels[indices]
            cell_type_labels = cell_type_labels[indices]
            n_cells = max_cells_for_lisi
        
        distances = squareform(pdist(embedding, metric='euclidean'))
        
        if k is None:
            k = max(5, n_cells // 100)
            k = min(k, 100)
        
        indices = np.argsort(distances, axis=1)[:, 1:k+1]
        
        iLISI_scores = []
        cLISI_scores = []
        
        for i in range(n_cells):
            neighbor_batches = batch_labels[indices[i]]
            unique_batches, counts = np.unique(neighbor_batches, return_counts=True)
            proportions = counts / k
            simpson_index = np.sum(proportions ** 2)
            lisi_score = 1 / simpson_index if simpson_index > 0 else 0
            iLISI_scores.append(lisi_score)
            
            neighbor_types = cell_type_labels[indices[i]]
            unique_types, counts = np.unique(neighbor_types, return_counts=True)
            proportions = counts / k
            simpson_index = np.sum(proportions ** 2)
            lisi_score = 1 / simpson_index if simpson_index > 0 else 0
            cLISI_scores.append(lisi_score)
        
        return {
            "iLISI_mean": np.mean(iLISI_scores),
            "1-cLISI_mean": 1- np.mean(cLISI_scores)
        }
    
    def compute_ari(self, embedding, cell_type_labels, distance='P'):
        """计算调整兰德指数（ARI） - 使用层次聚类配合自定义距离矩阵"""
        # 重置随机种子
        self._reset_seed()
        
        n_cells = embedding.shape[0]
        n_clusters = len(np.unique(cell_type_labels))
        
        max_cells_for_ari = 20000
        if n_cells > max_cells_for_ari:
            # 使用实例的随机状态生成器
            indices = self.np_rng.choice(n_cells, size=max_cells_for_ari, replace=False)
            cell_type_labels = cell_type_labels[indices]
            embedding = embedding[indices]

        distances = squareform(pdist(embedding, metric='euclidean'))
        
        # 使用层次聚类
        clustering = AgglomerativeClustering(
            linkage='average', 
            n_clusters=n_clusters, 
            affinity='precomputed'
        ).fit(distances)
        cluster_labels = clustering.labels_
        
        return adjusted_rand_score(cell_type_labels, cluster_labels)
    
    def compute_kbet(self, embedding, batch_labels, k0=25, distance='P'):
        """计算kBET指标 - 修复随机性版本"""
        # 重置随机种子
        self._reset_seed()
        
        n_cells = embedding.shape[0]
        unique_batches = np.unique(batch_labels)
        n_batches = len(unique_batches)
        
        if n_batches <= 1:
            return {"kBET_mean": 1.0}
        
        max_cells_for_kbet = 20000
        if n_cells > max_cells_for_kbet:
            # 使用实例的随机状态生成器
            indices = self.np_rng.choice(n_cells, size=max_cells_for_kbet, replace=False)
            embedding = embedding[indices]
            batch_labels = batch_labels[indices]
            n_cells = max_cells_for_kbet
        
        distances = squareform(pdist(embedding, metric='euclidean'))
        
        k = min(k0, n_cells - 1)
        indices = np.argsort(distances, axis=1)[:, 1:k+1]
        
        global_counts = np.zeros(len(unique_batches))
        for j, batch in enumerate(unique_batches):
            global_counts[j] = np.sum(batch_labels == batch)
        global_prop = global_counts / n_cells
        
        kbet_scores = []
        
        for i in range(n_cells):
            neighbor_batches = batch_labels[indices[i]]
            obs_counts = np.zeros(len(unique_batches))
            for j, batch in enumerate(unique_batches):
                obs_counts[j] = np.sum(neighbor_batches == batch)
            
            exp_counts = global_prop * k
            exp_counts = np.where(exp_counts == 0, 1e-10, exp_counts)
            
            chi2_stat = np.sum((obs_counts - exp_counts) ** 2 / exp_counts)
            df = n_batches - 1
            p_value = 1 - chi2.cdf(chi2_stat, df)
            
            accept_batch_effect = 1 if p_value > 0.05 else 0
            kbet_scores.append(accept_batch_effect)
        
        return {"kBET_mean": np.mean(kbet_scores)}


class BaseModel(MetaModel, nn.Module):
    def __init__(self, cfgs: Dict[str, Any], training: bool = True):
        super().__init__()
        self.cfgs = cfgs
        self.training = training
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.task = cfgs['model_cfg']['tasks']
        self.dataset_name = cfgs['data_cfg']["dataset_name"]
        self.model_name = cfgs['model_cfg']["model"]
        self.topk = 1 if cfgs['topk'] is None else cfgs['topk']
        self.seed = 1 if cfgs['seed'] is None else cfgs['seed']
        self.run_name =  self.dataset_name + "_" + self.model_name + f"_top{self.topk}_{self.seed}"
        self.wandb_run_id = wandb.run.id if wandb.run is not None else None

        self.label_encoder = LabelEncoder()

        self.cell_type_descriptions = {}
        adata = self.read_adata(cfgs['data_cfg']['dataset_name'])
        
        if self.task == "perturbation":
            self.pert_num = len(set(adata.obs['condition']))
            
        self.cell_type_num = len(set(adata.obs['celltype']))
        self.cell_dim_num = adata.shape[1]

        self.data_sub = None
        self.fitted = False
        self.downstream_tasks = cfgs['model_cfg']["tasks"]
        self.to(self.device)
        
        self.build_network(cfgs['model_cfg'])
        if self.task == "embedding_extraction":
            self.get_loader(cfgs['data_cfg'], train=True)
        else:
            self.get_loader(cfgs['data_cfg'], train=False)
        self.loss = nn.CrossEntropyLoss()


    def build_network(self, model_cfg: Dict[str, Any]):
        """构建网络结构"""
        if 'tradition_methods' in model_cfg.keys():
            self.Backbone = self.get_backbone(model_cfg['tradition_methods'])

    def get_loader(self, data_cfg, train=True):
        self.train_loader = self.form_loader()
        return 

    def form_loader(self):
        dataloader = None
        return dataloader
    
    def read_adata(self, type):
        return getattr(Data_zoo, "read_" + type)(self.cfgs['data_cfg'])

    def save_ckpt(self, iteration):
        return

    def resume_ckpt(self, restore_hint):
        return
    
    def inputs_pretreament(self, adata, output_dir, output_prefix):
        return adata

    def train_step(self, loss_sum) -> bool:
        return True

    def get_fewshot_adata(self, adata, nshot=1, seed=None, label_key='celltype'):
        original_state = np.random.get_state()

        if seed is not None:
            np.random.seed(seed)

        labels = adata.obs[label_key]
        unique_labels = labels.unique()
        label_to_indices = {}
        train_idx = []

        if self.task == "perturbation":
            for label in unique_labels:
                indices = np.where(labels == label)[0]

                if len(indices) == 0:
                    continue

                nshot_actual = min(nshot, len(indices))
                selected_indices = np.random.choice(indices, nshot_actual, replace=False)
                train_idx.extend(selected_indices)

                train_idx = np.random.permutation(train_idx).tolist()
        else:
            for label in unique_labels:
                indices = np.where(labels == label)[0]
                shuffled_indices = np.random.permutation(indices)
                label_to_indices[label] = shuffled_indices

            for label in unique_labels:
                idxs = label_to_indices[label][:nshot]
                train_idx.extend(idxs)

        np.random.set_state(original_state)
        return train_idx

    def build_fixed_topk_cluster_mask(self, adata, cluster_key="cluster", mean_thres=0.01, std_thres=5.0, topk_per_cluster=50, min_cells=10):
        assert cluster_key in adata.obs.columns, f"聚类列 '{cluster_key}' 不存在于 adata.obs 中"

        if isinstance(adata.X, np.ndarray):
            X = adata.X
        else:
            X = adata.X.toarray()

        N, G = X.shape
        clusters = adata.obs[cluster_key].astype(str).values

        cluster_dict = {}
        for idx, cl in enumerate(clusters):
            cluster_dict.setdefault(cl, []).append(idx)

        selected_gene_indices = set()
        for cl, idxs in cluster_dict.items():
            n_cells = len(idxs)
            if n_cells < min_cells:
                continue
            expr = X[idxs]
            mean_expr = expr.mean(axis=0)
            std_expr = expr.std(axis=0)
            condition_mask = (mean_expr > mean_thres) & (std_expr < std_thres)
            candidate_genes = np.where(condition_mask)[0]
            if len(candidate_genes) == 0:
                continue
            candidate_scores = mean_expr[candidate_genes]
            topk_size = min(topk_per_cluster, len(candidate_genes))
            top_indices = np.argsort(-candidate_scores)[:topk_size]
            selected_in_cluster = candidate_genes[top_indices]
            selected_gene_indices.update(selected_in_cluster)

        selected_genes = sorted(selected_gene_indices)
        mask = torch.zeros((N, G), dtype=torch.bool)
        mask[:, selected_genes] = True
        return selected_genes, mask

    def get_control_map_path(self, dataset_name, split_type):
        """生成control_map的存储路径"""
        save_dir = os.path.join("/usr/storage/yongjie/control_maps", f"{dataset_name}")
        os.makedirs(save_dir, exist_ok=True)
        return os.path.join(save_dir, f"{split_type}_control_map.pkl")

    def save_control_map(self, control_map, dataset_name, split_type):
        """保存control_map到文件"""
        filename = self.get_control_map_path(dataset_name, split_type)
        with open(filename, 'wb') as f:
            pickle.dump(control_map, f)
        print(f"Control map saved to {filename}")

    def load_control_map(self, dataset_name, split_type):
        """从文件加载control_map"""
        filename = self.get_control_map_path(dataset_name, split_type)
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                control_map = pickle.load(f)
            print(f"Control map loaded from {filename}")
            return control_map
        return None

    def get_embedding_dir_and_filename(self):
        """生成嵌入文件的存储目录和路径"""
        # Nicheformer 使用单独的文件夹
        if self.model_name == 'Nicheformer':
            base_dir = "/usr/storage/yongjie/embeddings_update_niche"
        else:
            base_dir = "/usr/storage/yongjie/embeddings_update"
        
        save_dir = os.path.join(base_dir, f"{self.dataset_name}_{self.model_name}")
        os.makedirs(save_dir, exist_ok=True)
        return save_dir, os.path.join(save_dir, "all.pkl")

    def save_embeddings(self, cell_embs, labels, raw_exprs, cell_ids):
        """保存嵌入到文件"""
        save_dir, filename = self.get_embedding_dir_and_filename()
        with open(filename, 'wb') as f:
            pickle.dump({"cell_embs": cell_embs, "labels": labels, "raw_exprs": raw_exprs, "cell_ids": cell_ids}, f)
        print(f"Embeddings saved to {filename}")

    def load_embeddings(self):
        """从文件加载嵌入"""
        _, filename = self.get_embedding_dir_and_filename()
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            print(f"Embeddings loaded from {filename}")
            return data["raw_exprs"], data["cell_embs"], data["labels"], data["cell_ids"]
        return None

    def perform_clustering(self, cell_embs, labels):
        """执行聚类任务"""
        input_dict = {"cell_emb": cell_embs, "label": labels}
        metric = self.metric(input_dict, "clustering")
        return metric

    def extract_cell_embeddings(self):
        """提取所有数据的细胞嵌入(cell embeddings)，支持从缓存加载"""
        cached = self.load_embeddings()
        if cached is not None:
            return cached
        
        cell_embs = []
        labels = []
        raw_exprs = []
        cell_ids = []
        
        if self.model_name in ["PCA_model", "UMAP", "scVI"]:
            for inputs in tqdm(self.all_loader):
                raw_expr, cell_emb, label = self.forward(inputs)
                raw_exprs.append(raw_expr)
                cell_embs.append(cell_emb)
                labels.append(label)
            cell_embs = torch.cat(cell_embs, dim=0).cpu().numpy()
            labels = torch.cat(labels, dim=0).cpu().numpy()
            raw_exprs = np.concatenate(raw_exprs, axis=0)
        else:
            with torch.no_grad():
                self.model.eval()
                for inputs in tqdm(self.all_loader):
                    raw_expr, cell_emb, label = self.forward(inputs)
                    raw_exprs.append(raw_expr.numpy())
                    cell_embs.append(cell_emb.cpu().numpy())
                    labels.append(label.cpu().numpy())
                cell_embs = np.concatenate(cell_embs, axis=0)
                labels = np.concatenate(labels, axis=0)
                raw_exprs = np.concatenate(raw_exprs, axis=0)
        
        cell_ids = np.arange(len(cell_embs))

        self.save_embeddings(cell_embs, labels, raw_exprs, cell_ids)
        return raw_exprs, cell_embs, labels, cell_ids

    def embedding_extraction(self, cfgs):
        """提取嵌入"""
        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()
        return cell_embs, labels

    def no_finetuning_cluster(self, cfgs):
        """提取嵌入 + 聚类"""
        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()

        has_nan = np.isnan(cell_embs).any()
        if has_nan:
            mask = ~np.isnan(cell_embs).any(axis=1)
            cell_embs = cell_embs[mask]
            labels = labels[mask]
        
        pca_model = PCA(n_components=256)
        cell_embs = pca_model.fit_transform(cell_embs)

        metric = self.perform_clustering(cell_embs, labels)
        return cell_embs, labels

    def no_finetuning_correction(self, cfgs):
        """提取批次校正后的嵌入并计算correction指标"""
        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()

        has_nan = np.isnan(cell_embs).any()
        if has_nan:
            mask = ~np.isnan(cell_embs).any(axis=1)
            cell_embs = cell_embs[mask]
            labels = labels[mask]

        pca_model = PCA(n_components=256)
        cell_embs = pca_model.fit_transform(cell_embs)

        # 确保 batch_labels 的长度与 cell_embs 一致
        # 优先使用过滤后的 adata（如果存在，说明数据被预处理过滤过）
        if hasattr(self, 'adata_filtered') and self.adata_filtered is not None:
            # 使用过滤后的 adata，其细胞数量应该与 cell_embs 一致
            if len(self.adata_filtered) == len(cell_embs):
                batch_labels = pd.Categorical(self.adata_filtered.obs['batch'].values)
            else:
                raise ValueError(
                    f"Batch labels mismatch! Embeddings count ({len(cell_embs)}) "
                    f"does not match adata_filtered ({len(self.adata_filtered)})."
                )
        elif len(cell_ids) == len(cell_embs) and len(cell_ids) <= len(self.adata_all):
            # 检查 cell_ids 是否是有效的索引
            if np.all(cell_ids < len(self.adata_all)) and np.all(cell_ids >= 0):
                # cell_ids 是有效的索引，使用它们来索引 batch_labels
                batch_labels = pd.Categorical(self.adata_all.obs['batch'].values[cell_ids])
            else:
                raise ValueError(
                    f"Batch labels mismatch! cell_ids are not valid indices for adata_all."
                )
        else:
            # 长度不匹配
            raise ValueError(
                f"Batch labels mismatch! Embeddings count ({len(cell_embs)}) "
                f"does not match adata_filtered ({len(self.adata_filtered) if hasattr(self, 'adata_filtered') and self.adata_filtered is not None else 0}) "
                f"or provided cell_ids."
            )

        ho = harmonypy.run_harmony(cell_embs, pd.DataFrame({'batch': batch_labels}), ['batch'])
        
        cell_embs = ho.Z_corr.T

        # 计算correction指标
        input_dict = {
            'embedding': cell_embs,
            'batch_labels': batch_labels,
            'cell_type_labels': labels
        }
        metrics = self.metric(input_dict, task="correction")
        
        return cell_embs, labels, batch_labels
    
    def adapter_finetuning_annotation(self, cfgs):
        """提取嵌入 + 训练测试集划分 + 数据标准化 + 微调 + 注释"""
        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()

        has_nan = np.isnan(cell_embs).any()
        if has_nan:
            mask = ~np.isnan(cell_embs).any(axis=1)
            cell_embs = cell_embs[mask]
            labels = labels[mask]

        X_train, X_test, y_train, y_test = train_test_split(
            cell_embs, labels, test_size=0.2, random_state=cfgs['seed']
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        adata_train = ad.AnnData(X=X_train_scaled)
        adata_train.obs['celltype'] = y_train
        fewshot_idx = self.get_fewshot_adata(adata_train, self.topk, self.seed)
        adata_fewshot = adata_train[fewshot_idx]
        fewshot_dataset = TensorDataset(torch.FloatTensor(adata_fewshot.X), torch.LongTensor(adata_fewshot.obs['celltype']))
        self.fewshot_loader = DataLoader(fewshot_dataset, batch_size=64, shuffle=True)

        test_dataset = TensorDataset(torch.FloatTensor(X_test_scaled), torch.LongTensor(y_test))
        self.test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        for epoch in range(500):
            running_loss = 0.0
            correct = 0
            total = 0
            self.classify.train()
            for inputs, label in self.fewshot_loader:
                if inputs.size(0) == 1:
                    continue
                inputs = inputs.to(self.device)
                label = label.to(self.device)
                logit = self.forward_annotation(inputs)
                loss = self.loss(logit, label)

                self.optimizer_classify.zero_grad()
                loss.backward()
                self.optimizer_classify.step()

                running_loss += loss.item()
                _, predicted = torch.max(logit.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()
        
        test_preds = []
        test_labels = []
        self.classify.eval()
        with torch.no_grad():
            for inputs, label in self.test_loader:
                inputs = inputs.to(self.device)
                label = label.to(self.device)
                logit = self.forward_annotation(inputs)
                pred = torch.softmax(logit, dim=1).argmax(dim=1)
                test_preds.append(pred.cpu().numpy())
                test_labels.append(label.cpu().numpy())

        preds = np.concatenate([x.ravel() for x in test_preds])
        labels = np.concatenate([x.ravel() for x in test_labels])
        input_dict = {"pred":preds, "label":labels}

        metric = self.metric(input_dict, "annotation")
        return labels, preds

    def adapter_finetuning_reconstruction(self, cfgs):
        """提取原始数据和嵌入 + 训练验证测试集划分 + 微调 + 重建"""
        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()
        hvg_sorted = self.adata_all.var[self.adata_all.var.highly_variable].sort_values('dispersions_norm', ascending=False)

        has_nan = np.isnan(cell_embs).any()
        if has_nan:
            mask = ~np.isnan(cell_embs).any(axis=1)
            cell_embs = cell_embs[mask]
            raw_exprs = raw_exprs[mask]
            labels = labels[mask]
            cell_ids = cell_ids[mask]

        X_train, X_temp, y_train, y_temp = train_test_split(
            np.arange(len(cell_embs)), labels, 
            test_size=0.2, random_state=cfgs['seed']
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5, random_state=cfgs['seed']
        )

        scaler = StandardScaler()
        cell_embs_train_scaled = scaler.fit_transform(cell_embs[X_train])
        cell_embs_val_scaled = scaler.transform(cell_embs[X_val])
        cell_embs_test_scaled = scaler.transform(cell_embs[X_test])

        cell_embs_scaled = np.zeros_like(cell_embs)
        cell_embs_scaled[X_train] = cell_embs_train_scaled
        cell_embs_scaled[X_val] = cell_embs_val_scaled
        cell_embs_scaled[X_test] = cell_embs_test_scaled

        adata_train = ad.AnnData(X=raw_exprs[X_train])
        adata_train.obs['celltype'] = labels[X_train]
        adata_train.obsm['cell_emb'] = cell_embs_scaled[X_train]

        fewshot_idx = self.get_fewshot_adata(adata_train, self.topk, self.seed)
        X_fewshot = X_train[fewshot_idx]

        total_genes = raw_exprs.shape[1]
        top_genes = hvg_sorted.head(400).index.tolist()
        selected_gene_indices = [i for i, gene in enumerate(self.adata_all.var_names) if gene in set(top_genes)]
        # if total_genes < 1000000000000000:
        #     selected_gene_indices = list(range(total_genes))
        # else:
        #     selected_gene_indices, cluster_mask = self.build_fixed_topk_cluster_mask(adata_train, cluster_key="celltype", topk_per_cluster=50)

        full_expr_selected = np.zeros((raw_exprs.shape[0], total_genes))
        full_expr_selected[:, selected_gene_indices] = raw_exprs[:, selected_gene_indices]

        fewshot_mask = torch.zeros((len(X_fewshot), total_genes), dtype=torch.bool)
        fewshot_mask[:, selected_gene_indices] = 1
        
        val_mask = torch.zeros((len(X_val), total_genes), dtype=torch.bool)
        val_mask[:, selected_gene_indices] = 1
        
        test_mask = torch.zeros((len(X_test), total_genes), dtype=torch.bool)
        test_mask[:, selected_gene_indices] = 1

        cell_embs_tensor = torch.FloatTensor(cell_embs_scaled)
        full_expr_tensor = torch.FloatTensor(full_expr_selected)

        fewshot_embs = cell_embs_tensor[X_fewshot]
        fewshot_expr = full_expr_tensor[X_fewshot]

        self.fewshot_loader = DataLoader(
            TensorDataset(fewshot_embs, fewshot_expr, fewshot_mask),
            batch_size=64, shuffle=True
        )

        val_embs = cell_embs_tensor[X_val]
        val_expr = full_expr_tensor[X_val]
        
        self.valid_loader = DataLoader(
            TensorDataset(val_embs, val_expr, val_mask),
            batch_size=64, shuffle=False
        )

        test_embs = cell_embs_tensor[X_test]
        test_expr = full_expr_tensor[X_test]
            
        self.test_loader = DataLoader(
            TensorDataset(test_embs, test_expr, test_mask),
            batch_size=64, shuffle=False
        )
        
        best_metric = float("inf")
        no_improve = 0
        patience = 5
        delta = 1e-4
        best_state_dict = None

        for epoch in range(500):
            self.restruct.train()
            running_loss = 0.0
            batch_count = 0
            for cell_emb, expr, mask in self.fewshot_loader:
                cell_emb = cell_emb.to(self.device)
                expr = expr.to(self.device)
                mask = mask.to(self.device)
                
                pred = self.forward_reconstruction(cell_emb)
                loss = F.mse_loss(pred[mask], expr[mask])

                self.optimizer_restruct.zero_grad()
                loss.backward()
                self.optimizer_restruct.step()

                running_loss += loss.item()
                batch_count += 1

            if (epoch + 1) % 20 == 0:
                self.restruct.eval()
                recon_list, truth_list = [], []

                with torch.no_grad():
                    for cell_emb, expr, mask in self.valid_loader:
                        cell_emb = cell_emb.to(self.device)
                        expr = expr.to(self.device)
                        mask = mask.to(self.device)

                        pred = self.forward_reconstruction(cell_emb)

                        original_shape = (expr.shape[0], len(selected_gene_indices))
                        pred = pred[mask].reshape(original_shape)
                        expr = expr[mask].reshape(original_shape)
                        recon_list.append(pred.cpu().numpy())
                        truth_list.append(expr.cpu().numpy())

                valid_input = {
                    "recon": np.concatenate(recon_list, 0),
                    "truth": np.concatenate(truth_list, 0),
                }

                val_metric = mean_squared_error(valid_input["truth"], valid_input["recon"])

                if val_metric < best_metric - delta:
                    best_metric = val_metric
                    best_state_dict = self.restruct.state_dict()
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= patience:
                    break

        if best_state_dict is not None:
            self.restruct.load_state_dict(best_state_dict)

        self.restruct.eval()
        recon_list, truth_list = [], []

        with torch.no_grad():
            for cell_emb, expr, mask in self.test_loader:
                cell_emb = cell_emb.to(self.device)
                expr = expr.to(self.device)

                pred = self.forward_reconstruction(cell_emb)

                original_shape = (expr.shape[0], len(selected_gene_indices))
                pred = pred[mask].reshape(original_shape)
                expr = expr[mask].reshape(original_shape)
                recon_list.append(pred.cpu().numpy())
                truth_list.append(expr.cpu().numpy())

        recon = np.concatenate(recon_list, 0)
        truth = np.concatenate(truth_list, 0)
        test_input = {
            "recon": recon,
            "truth": truth,
        }
        final_score = self.metric(test_input, task="reconstruction")
        return recon, truth

    def adapter_finetuning_perturbation(self, cfgs, eps=1e-3):
        """提取原始数据和嵌入 + 对照组匹配 + 固定测试集 + 训练验证划分 + 微调 + 扰动"""
        save_dir = "/usr/storage/yongjie/perturbation_results"
        os.makedirs(save_dir, exist_ok=True)

        filename = f"{self.dataset_name}_{self.model_name}_seed{cfgs['seed']}_topk{self.topk}.pkl"
        save_path = os.path.join(save_dir, filename)

        if os.path.exists(save_path):
            with open(save_path, 'rb') as f:
                test_input = pickle.load(f)
            return test_input["recon"].X, test_input["truth"].X

        raw_exprs, cell_embs, labels, cell_ids = self.extract_cell_embeddings()
        conditions = self.adata_all.obs['condition'].values
        controls = self.adata_all.obs['control'].values

        has_nan = np.isnan(cell_embs).any()
        if has_nan:
            mask = ~np.isnan(cell_embs).any(axis=1)
            cell_embs = cell_embs[mask]
            raw_exprs = raw_exprs[mask]
            labels = labels[mask]
            cell_ids = cell_ids[mask]
            conditions = conditions[mask]
            controls = controls[mask]

        is_perturbation = controls != 1
        perturb_indices = np.where(is_perturbation)[0]
        control_indices = np.where(~is_perturbation)[0]
        
        all_control_map = self.load_control_map(self.dataset_name, "all")
        if all_control_map is None:
            all_control_map = match_controls(perturb_indices, control_indices, labels, conditions)
            self.save_control_map(all_control_map, self.dataset_name, "all")

        perturb_indices_list = list(perturb_indices)
        perturb_train_val, perturb_test = train_test_split(
            perturb_indices_list, test_size=0.1, random_state=42  # 固定10%作为测试集
        )
        perturb_train, perturb_val = train_test_split(
            perturb_train_val, test_size=0.1111, random_state=cfgs['seed']  # 训练:验证=8:1
        )

        train_control_map = {idx: all_control_map[idx] for idx in perturb_train if idx in all_control_map}
        val_control_map = {idx: all_control_map[idx] for idx in perturb_val if idx in all_control_map}
        test_control_map = {idx: all_control_map[idx] for idx in perturb_test if idx in all_control_map}

        adata_train = create_perturbation_adata(
            perturb_train, train_control_map, raw_exprs, cell_embs, labels, cell_ids, conditions, controls
        )

        adata_val = create_perturbation_adata(
            perturb_val, val_control_map, raw_exprs, cell_embs, labels, cell_ids, conditions, controls
        )

        adata_test = create_perturbation_adata(
            perturb_test, test_control_map, raw_exprs, cell_embs, labels, cell_ids, conditions, controls
        )

        X_train_fewshot = self.get_fewshot_adata(adata_train, self.topk, self.seed, label_key="condition")
        adata_fewshot = adata_train[X_train_fewshot].copy()

        self.pert_fewshotloader = DataLoader(
            PerturbationMatchingDataset(adata_fewshot),
            batch_size=64,
            collate_fn=collate_fn,
            shuffle=True
        )
        
        self.pert_validloader = DataLoader(
            PerturbationMatchingDataset(adata_val), 
            batch_size=64, 
            collate_fn=collate_fn,
            shuffle=False
        )
        
        self.pert_testloader = DataLoader(
            PerturbationMatchingDataset(adata_test), 
            batch_size=64, 
            collate_fn=collate_fn,
            shuffle=False
        )

        best_metric = float("inf")
        no_improve = 0
        patience = 5
        delta = 1e-4
        best_state_dict = None

        for epoch in range(500):
            self.pert_decoder.train()
            running_loss = 0.0

            for batch in self.pert_fewshotloader:
                ctrl_emb, pert_emb, pert_id, pert_expr, ctrl_expr = batch
                ctrl_emb, pert_emb, pert_id = ctrl_emb.to(self.device), pert_emb.to(self.device), pert_id.to(self.device)
                pert_expr, ctrl_expr = pert_expr.to(self.device), ctrl_expr.to(self.device)

                pred_expr = self.forward_perturbation(ctrl_emb, pert_id, ctrl_expr)

                loss_expr = F.mse_loss(pred_expr, pert_expr)

                lfc_true = torch.log2(torch.clamp(pert_expr, min=eps)) - torch.log2(torch.clamp(ctrl_expr, min=eps))
                lfc_pred = torch.log2(torch.clamp(pred_expr, min=eps)) - torch.log2(torch.clamp(ctrl_expr, min=eps))
                
                expr_threshold = 0.5
                mask = (pert_expr > expr_threshold) & (ctrl_expr > expr_threshold)
                lfc_true_masked = lfc_true[mask]
                lfc_pred_masked = lfc_pred[mask]

                loss_lfc = F.mse_loss(lfc_pred_masked, lfc_true_masked)

                loss = loss_expr + 1.0 * loss_lfc

                self.optimizer_pert.zero_grad()
                loss.backward()
                self.optimizer_pert.step()

                running_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                self.pert_decoder.eval()
                all_pred, all_true, all_ctrl = [], [], []

                with torch.no_grad():
                    for batch in self.pert_validloader:
                        ctrl_emb, pert_emb, pert_id, pert_expr, ctrl_expr = batch
                        ctrl_emb, pert_emb, pert_id = ctrl_emb.to(self.device), pert_emb.to(self.device), pert_id.to(self.device)
                        pert_expr, ctrl_expr = pert_expr.to(self.device), ctrl_expr.to(self.device)

                        pred_expr = self.forward_perturbation(ctrl_emb, pert_id, ctrl_expr)

                        all_pred.append(pred_expr.cpu().numpy())
                        all_true.append(pert_expr.cpu().numpy())
                        all_ctrl.append(ctrl_expr.cpu().numpy())

                valid_input = {
                    "recon": np.concatenate(all_pred, 0),
                    "truth": np.concatenate(all_true, 0),
                    "ctrl":  np.concatenate(all_ctrl, 0),
                }

                val_metric = mean_squared_error(valid_input["truth"], valid_input["recon"])

                if val_metric < best_metric - delta:
                    best_metric = val_metric
                    best_state_dict = self.pert_decoder.state_dict()
                    no_improve = 0
                else:
                    no_improve += 1
        
                if no_improve >= patience:
                    break

        if best_state_dict is not None:
            self.pert_decoder.load_state_dict(best_state_dict)

        self.pert_decoder.eval()
        all_pred, all_true, all_ctrl, all_pert_id = [], [], [], []
        
        with torch.no_grad():
            for batch in self.pert_testloader:
                ctrl_emb, pert_emb, pert_id, pert_expr, ctrl_expr = batch
                ctrl_emb, pert_emb, pert_id = ctrl_emb.to(self.device), pert_emb.to(self.device), pert_id.to(self.device)
                pert_expr, ctrl_expr = pert_expr.to(self.device), ctrl_expr.to(self.device)

                pred_expr = self.forward_perturbation(ctrl_emb, pert_id, ctrl_expr)

                all_pred.append(pred_expr.cpu().numpy())
                all_true.append(pert_expr.cpu().numpy())
                all_ctrl.append(ctrl_expr.cpu().numpy())

        pred_exprs = np.concatenate(all_pred, 0)
        true_exprs = np.concatenate(all_true, 0)
        ctrl_exprs = np.concatenate(all_ctrl, 0)

        test_input = {
            "recon": pred_exprs,
            "truth": true_exprs,
            "ctrl": ctrl_exprs,
        }

        final_score = self.metric(test_input, task="perturbation")

        adata_pred, adata_real = create_evaluation_adata(
            pert_indices=perturb_test,
            control_map=test_control_map,
            raw_exprs=raw_exprs,  # 所有细胞的原始表达量
            pred_exprs=pred_exprs,  # 模型预测的扰动表达量
            labels=labels,
            cell_ids=cell_ids,
            conditions=conditions,
            controls=controls
        )

        test_input_vcc = {
            "recon": adata_pred,
            "truth": adata_real,
        }

        print(f"Saving test_input to {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(test_input_vcc, f)
        return adata_pred.X, adata_real.X

    def full_finetuning_annotation(self, cfgs):
        print("start full finetuning annotation")

        for epoch in range(500):
            embeddings = []
            logits = []
            labels = []
            running_loss = 0.0
            correct = 0
            total = 0

            for inputs in self.fewshot_loader:
                logit, label, cell_emb = self.forward(inputs)
                loss = self.loss(logit,label)
                loss.backward()

                if hasattr(self, 'classify') and self.classify is not None:
                    self.optimizer_classify.step()
                    self.optimizer_classify.zero_grad()

                self.optimizer.step()
                self.optimizer.zero_grad()
                
                running_loss += loss.item()
                _, predicted = torch.max(logit.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()

        preds = []
        labels = []
        cell_embs = []
        with torch.no_grad():
            if self.model_name not in ["PCA_model","UMAP","scVI"]:
                self.model.eval()
            for inputs in self.test_loader:
                logit, label, cell_emb = self.forward(inputs)
                pred = torch.softmax(logit, dim=1).argmax(dim=1)
                preds.append(pred.cpu().numpy())
                labels.append(label.cpu().numpy())
                cell_embs.append(cell_emb.cpu().numpy())

        preds = np.concatenate([x.ravel() for x in preds])
        labels = np.concatenate([x.ravel() for x in labels])
        cell_emb = np.concatenate(cell_embs,0)
        input_dict = {"pred":preds, "label":labels, "cell_emb":cell_emb}
        metric = self.metric(input_dict, "annotation")

        return np.vstack(cell_embs), np.hstack(labels), np.hstack(preds)
        
    def metric(self, input, task):
        if task == "clustering":
            cell_emb, label = input["cell_emb"], input["label"]
            print(f"cell_emb shape: {cell_emb.shape}, label shape: {label.shape}")
            class_num = len(np.unique(label))

            cluster = "hierarchical"
            if cluster == "kmeans":
                kmeans = KMeans(n_clusters=class_num, random_state=0).fit(cell_emb)
                preds = kmeans.labels_
                cluster_centers = kmeans.cluster_centers_
            if cluster == "louvain":
                knn_graph = kneighbors_graph(cell_emb, n_neighbors=15, mode='connectivity', include_self=False)
                adj = knn_graph.toarray()
                sources, targets = np.where(adj > 0)

                g = ig.Graph(directed=False)
                g.add_vertices(cell_emb.shape[0])
                g.add_edges(list(zip(sources, targets)))

                partition = louvain.find_partition(g, louvain.ModularityVertexPartition)
                preds = np.array(partition.membership)

                cluster_centers = np.array([
                    cell_emb[np.where(preds == i)].mean(axis=0) for i in range(len(np.unique(preds)))
                ])
            if cluster == "hierarchical":
                adata = AnnData(cell_emb)
                adata.obs['cell_type'] = pd.Categorical(label)
                adata.obsm['pca'] = cell_emb
                res_max, nmi_max, nmi_all = scib.metrics.clustering.opt_louvain(
                    adata,
                    label_key="cell_type",
                    cluster_key="cluster",
                    use_rep='pca',
                    function=scib.metrics.nmi,
                    plot=False,
                    verbose=False,
                    inplace=True,
                    force=True,
                )
                preds = adata.obs['cluster'].values
                unique_clusters = np.unique(preds)
                cluster_centers = np.array([
                    cell_emb[preds == cluster].mean(axis=0) for cluster in unique_clusters
                ])

            acc_value = cluster_acc(label, preds)

            acc_nmi = normalized_mutual_info_score(label, preds)

            acc_ari = adjusted_rand_score(label, preds)
            
            acc_asw = silhouette_score(cell_emb, label,  metric='euclidean')
            acc_asw = (acc_asw + 1 )/2

            dict_metric = {
                f"acc": acc_value,
                f"nmi": acc_nmi,
                f"ari": acc_ari,
                f"asw": acc_asw,
                f"AvgBio": np.mean([acc_nmi, acc_ari, acc_asw])
            }

        if task == "correction":
            metrics_calculator = CorrectionMetrics(random_seed=42, percent_extract=0.8, n_iterations=20)

            embedding = input['embedding']
            batch_labels = input['batch_labels']
            cell_type_labels = input['cell_type_labels']

            asw_scores = metrics_calculator.compute_asw(embedding, batch_labels, cell_type_labels)
            lisi_scores = metrics_calculator.compute_lisi(embedding, batch_labels, cell_type_labels)

            asw_celltype = asw_scores.get("ASW_celltype_norm", 0)
            asw_batch = asw_scores.get("1-ASW_batch_norm", 0)
            ilisi_batch = lisi_scores.get("iLISI_mean", 0)
            clisi_celltype = lisi_scores.get("1-cLISI_mean", 0)

            dict_metric = {"ASW_celltype":asw_celltype, "1-ASW_batch":asw_batch, "ilisi_batch": ilisi_batch, "1-cLISI_mean":clisi_celltype}

        if task == "annotation":
            pred, label = input["pred"], input["label"]
            acc = accuracy_score(pred, label)

            f1 = f1_score(pred, label, average=None)
            precision = precision_score(pred, label, average=None)
            recall = recall_score(pred, label, average=None)
            f1_marco = f1_score(pred, label, average='macro')

            precision_marco = precision_score(pred, label, average='macro')

            recall_marco = recall_score(pred, label, average='macro')

            dict_metric = {"acc":acc, "f1_m": f1_marco, "precision_marco": precision_marco, "recall_marco": recall_marco }

        elif task == "reconstruction":
            recon = input["recon"]
            truth = input["truth"]

            mse_expr = mean_squared_error(truth, recon) # mse

            pearsons  = [pearsonr(p, t)[0] for p, t in zip(recon, truth)]
            spearmans = [spearmanr(p, t)[0] for p, t in zip(recon, truth)]
            pearson_mean  = float(np.nanmean(pearsons)) # pearson
            spearman_mean = float(np.nanmean(spearmans)) # spearman

            sign_true = np.sign(truth - np.mean(truth, axis=1, keepdims=True))
            sign_pred = np.sign(recon - np.mean(recon, axis=1, keepdims=True))
            sign_agree = float((sign_true == sign_pred).mean()) # sign

            k = self.cfgs.get('topk', 50)  # 默认50，可通过命令行--topk指定
            overlaps = [
                len(set(np.argsort(-p)[:k]) & set(np.argsort(-t)[:k])) / k 
                for p, t in zip(recon, truth)
            ]
            topk_overlap_mean = float(np.mean(overlaps)) # top-k 表达基因重合度

            dict_metric = {
                "MSE_expr"       : mse_expr,
                "Pearson_expr"   : pearson_mean,
                "Spearman_expr"  : spearman_mean,
                "Sign_agree"     : sign_agree,
                f"Top{k}_overlap": topk_overlap_mean,
            }

        elif task == "perturbation":
            recon  = input["recon"]
            truth  = input["truth"]
            ctrl   = input["ctrl"]
            
            eps = 1e-3

            mse_expr = mean_squared_error(truth, recon) # mse

            lfc_true = np.log2(truth + eps) - np.log2(ctrl + eps)
            lfc_pred = np.log2(recon + eps) - np.log2(ctrl + eps)
            lfc_true = np.nan_to_num(lfc_true, nan=0.0, posinf=0.0, neginf=0.0)
            lfc_pred = np.nan_to_num(lfc_pred, nan=0.0, posinf=0.0, neginf=0.0) 
            mse_lfc = mean_squared_error(lfc_true, lfc_pred) # LFC (log‑fold‑change)

            pearsons  = [pearsonr(p, t)[0] for p, t in zip(lfc_pred, lfc_true)]
            spearmans = [spearmanr(p, t)[0] for p, t in zip(lfc_pred, lfc_true)]
            pearson_mean  = float(np.mean(pearsons))
            spearman_mean = float(np.mean(spearmans)) # Pearson / Spearman

            sign_true = np.sign(lfc_true)
            sign_pred = np.sign(lfc_pred)
            sign_agree = float((sign_true == sign_pred).mean()) # Sign Agreement

            k = 50
            overlaps = []
            for p, t in zip(lfc_pred, lfc_true):
                top_p = np.argsort(-p)[:k]
                down_p = np.argsort(p)[:k]
                top_t = np.argsort(-t)[:k]
                down_t = np.argsort(t)[:k]
                overlap_up = len(set(top_p) & set(top_t)) / k
                overlap_down = len(set(down_p) & set(down_t)) / k
                overlap_avg = (overlap_up + overlap_down) / 2
                overlaps.append(overlap_avg)
            topk_overlap_mean = float(np.mean(overlaps)) # Top-k 上下调基因重叠

            dict_metric = {
                "MSE_expr"      : mse_expr,
                "MSE_LFC"       : mse_lfc,
                "Pearson_LFC"   : pearson_mean,
                "Spearman_LFC"  : spearman_mean,
                "Sign_agree"    : sign_agree,
                f"Top{k}_overlap": topk_overlap_mean,
            }

        wandb.log(dict_metric)
        return dict_metric

    def forward(self, input_dict):
        """前向传播，根据任务类型返回不同的值
        
        对于extract_cell_embeddings等任务：返回 (raw_expr, cell_emb, label)
        对于full_finetuning_annotation任务：返回 (logit, label, cell_emb)
        """
        # 检测是否在annotation任务中（通过检查是否有classify head且任务类型）
        is_annotation_mode = (
            hasattr(self, 'task') and 
            self.task == "annotation" and 
            hasattr(self, 'classify') and 
            self.classify is not None and
            hasattr(self, '_full_finetuning_mode') and 
            self._full_finetuning_mode
        )
        
        # 获取原始表达量
        if 'original' in input_dict:
            raw_expr = input_dict['original']
        elif 'cell' in input_dict:
            raw_expr = input_dict['cell']
        else:
            raw_expr = input_dict.get('input', None)
        
        # 获取细胞嵌入
        if hasattr(self, 'model') and self.model is not None:
            try:
                if 'cell' in input_dict:
                    # 确保输入在正确的设备上
                    cell_input = input_dict['cell']
                    if isinstance(cell_input, torch.Tensor) and cell_input.device != self.device:
                        cell_input = cell_input.to(self.device)
                    cell_emb = self.model(cell_input)
                else:
                    # 确保输入在正确的设备上
                    if isinstance(raw_expr, torch.Tensor) and raw_expr.device != self.device:
                        raw_expr = raw_expr.to(self.device)
                    cell_emb = self.model(raw_expr)
            except Exception as e:
                print(f"Warning: Error in model forward pass: {e}. Using raw_expr as embedding.")
                # 如果模型出错，使用原始数据作为嵌入（降维场景）
                cell_emb = raw_expr
        else:
            # 如果没有模型，使用原始数据作为嵌入（降维场景）
            cell_emb = raw_expr
        
        # 获取标签
        label = input_dict.get('label', None)
        if label is None:
            label = input_dict.get('celltype_label', None)
        
        # 确保返回tensor格式
        if isinstance(raw_expr, np.ndarray):
            raw_expr = torch.tensor(raw_expr, dtype=torch.float32)
        if isinstance(cell_emb, np.ndarray):
            cell_emb = torch.tensor(cell_emb, dtype=torch.float32)
        if isinstance(label, np.ndarray):
            label = torch.tensor(label, dtype=torch.long)
        elif label is not None and not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        
        # 如果是annotation模式，返回(logit, label, cell_emb)
        if is_annotation_mode:
            logit = self.forward_annotation(cell_emb)
            return logit, label, cell_emb
        else:
            # 默认返回(raw_expr, cell_emb, label)
            return raw_expr, cell_emb, label

