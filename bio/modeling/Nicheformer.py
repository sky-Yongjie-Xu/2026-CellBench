import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.utils.data import DataLoader, Dataset

from .base_model import BaseModel
from .task_head import Decoder, PerturbDecoder, Pooler_classify


def _safe_to_csr(x):
    import scipy.sparse as sp

    if sp.issparse(x):
        return x.tocsr()
    return sp.csr_matrix(x)


def _remap_csr_columns(x_csr, col_map: np.ndarray, out_n_cols: int):
    import scipy.sparse as sp

    x_csr = x_csr.tocsr()
    n_rows = x_csr.shape[0]

    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    indices_parts = []
    data_parts = []

    nnz_total = 0
    for i in range(n_rows):
        start, end = x_csr.indptr[i], x_csr.indptr[i + 1]
        cols = x_csr.indices[start:end]
        mapped = col_map[cols]
        keep = mapped >= 0

        if keep.any():
            new_cols = mapped[keep]
            new_data = x_csr.data[start:end][keep]
            indices_parts.append(new_cols)
            data_parts.append(new_data)
            nnz_total += new_cols.shape[0]

        indptr[i + 1] = nnz_total

    if nnz_total == 0:
        return sp.csr_matrix((n_rows, out_n_cols), dtype=x_csr.dtype)

    indices = np.concatenate(indices_parts).astype(np.int32, copy=False)
    data = np.concatenate(data_parts)

    out = sp.csr_matrix((data, indices, indptr), shape=(n_rows, out_n_cols), dtype=x_csr.dtype)
    out.sum_duplicates()
    out.sort_indices()
    return out


def _sf_normalize_dense(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    counts = x.sum(axis=1)
    counts = counts + (counts == 0.0)
    scaling = 10000.0 / counts
    x *= scaling.reshape((-1, 1))
    return x


def _tokenize_dense_topk(x: np.ndarray, max_len: int, aux_tokens: int) -> np.ndarray:
    # x: (n_cells, n_genes)
    n_cells = x.shape[0]
    out = np.zeros((n_cells, max_len), dtype=np.int32)
    for i in range(n_cells):
        row = x[i]
        nz = np.nonzero(row)[0]
        if nz.size == 0:
            continue
        nz_sorted = nz[np.argsort(-row[nz])][:max_len]
        out[i, : nz_sorted.size] = (nz_sorted + aux_tokens).astype(np.int32)
    return out


@dataclass
class NicheformerPaths:
    hf_dir: str
    technology_mean_path: Optional[str]


class _NicheformerSeqDataset(Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, original_x: np.ndarray, labels: np.ndarray):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.original_x = original_x
        self.labels = labels

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'original': torch.tensor(self.original_x[idx], dtype=torch.float32),
            'celltype_labels': torch.tensor(self.labels[idx], dtype=torch.long),
            'cell_id': torch.tensor(idx, dtype=torch.long),
        }


class Nicheformer(BaseModel):
    def __init__(self, *args, **kwargs):
        super(Nicheformer, self).__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_vocab(self, vocab_path: str) -> Tuple[Dict[str, int], list[str]]:
        with open(vocab_path, 'r') as f:
            vocab = json.load(f)

        gene_items = [(k, v) for k, v in vocab.items() if isinstance(v, int) and v >= 30 and k.startswith('ENS')]
        gene_items.sort(key=lambda kv: kv[1])
        gene_ids = [k for k, _ in gene_items]
        return vocab, gene_ids

    def build_network(self, model_cfg: Dict[str, Any]):
        hf_dir = model_cfg.get(
            'hf_dir',
            'data_zoo/nicheformer-main/0ba4ba162f9ad3d6c8b713761954c31be2fa69ed',
        )
        if not os.path.isabs(hf_dir):
            hf_dir = os.path.join(os.getcwd(), hf_dir)

        vocab_path = os.path.join(hf_dir, 'vocab.json')
        self.vocab, self.gene_ids = self._load_vocab(vocab_path)
        self.aux_tokens = 30

        # context_length is total length; we will always prefix 3 metadata tokens
        with open(os.path.join(hf_dir, 'config.json'), 'r') as f:
            config = json.load(f)
        self.context_length = int(config.get('context_length', 1500))
        self.gene_context_length = max(1, self.context_length - 3)

        self.default_specie_token = int(model_cfg.get('specie_token', self.vocab.get('[SPECIES_human]', 5)))
        self.default_assay_token = int(model_cfg.get('assay_token', self.vocab.get('[TECH_10x_3_tp]', 15)))
        self.default_modality_token = int(model_cfg.get('modality_token', self.vocab.get('[MODALITY_dissociated]', 3)))

        technology_mean_path = model_cfg.get(
            'technology_mean_path',
            'data_zoo/nicheformer-main/data/model_means/dissociated_mean_script.npy',
        )
        if technology_mean_path is not None and not os.path.isabs(technology_mean_path):
            technology_mean_path = os.path.join(os.getcwd(), technology_mean_path)
        self.technology_mean = None
        if technology_mean_path and os.path.exists(technology_mean_path):
            self.technology_mean = np.load(technology_mean_path)

        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            hf_dir,
            trust_remote_code=True,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

        self.classify = Pooler_classify(512, self.cell_type_num).to(self.device)
        self.optimizer_classify = optim.Adam(self.classify.parameters(), lr=1e-3)

        self.restruct = Decoder(512, self.cell_dim_num).to(self.device)
        self.optimizer_restruct = optim.Adam(self.restruct.parameters(), lr=1e-3)

        if self.task == 'perturbation':
            self.pert_decoder = PerturbDecoder(
                emb_dim=512,
                pert_num=self.pert_num,
                gene_num=self.cell_dim_num,
                pert_emb_dim=128,
            ).to(self.device)
            self.optimizer_pert = optim.Adam(self.pert_decoder.parameters(), lr=1e-3)

    def _symbol_to_ensembl(self, gene_list, species='human'):
        """将基因符号转换为 Ensembl ID（与其他模型保持一致）"""
        try:
            import mygene
            mg = mygene.MyGeneInfo()
            result = mg.querymany(
                gene_list,
                scopes='symbol',
                fields='ensembl.gene',
                as_dataframe=True,
                species=species
            )
            # 与其他模型保持一致：使用 drop_duplicates 和 fillna('0')
            # 注意：drop_duplicates 会保持第一次出现的顺序
            result_dedup = result.reset_index().drop_duplicates(subset='query', keep='first')
            
            # 创建字典以保持输入顺序
            ensembl_dict = {}
            for idx, row in result_dedup.iterrows():
                query = row.get('query', '')
                ens_gene = row.get('ensembl.gene', '0')
                
                # 处理列表情况：如果 ensembl.gene 是列表，取第一个
                if isinstance(ens_gene, list):
                    if len(ens_gene) > 0:
                        ens_gene = ens_gene[0]
                    else:
                        ens_gene = '0'
                
                # 去掉版本号
                if pd.notna(ens_gene) and str(ens_gene) != '0':
                    ensembl_dict[query] = str(ens_gene).split('.')[0]
                else:
                    ensembl_dict[query] = '0'
            
            # 按照输入顺序返回，缺失的用 '0' 填充（与其他模型一致）
            ensembl_ids = [ensembl_dict.get(gene, '0') for gene in gene_list]
            return ensembl_ids
        except Exception as e:
            print(f"警告: 基因符号转 Ensembl ID 失败: {e}")
            return ['0'] * len(gene_list)

    def _check_gene_overlap(self, adata_gene_keys, gene_to_pos):
        """检查基因交集比例并返回诊断信息"""
        matched_genes = [g for g in adata_gene_keys if g in gene_to_pos]
        overlap_ratio = len(matched_genes) / len(adata_gene_keys) if len(adata_gene_keys) > 0 else 0.0
        
        # 检查是否有表达量
        import scipy.sparse as sp
        x = adata_gene_keys if hasattr(self, '_last_adata') else None
        if x is None:
            return overlap_ratio, len(matched_genes), len(adata_gene_keys)
        
        return overlap_ratio, len(matched_genes), len(adata_gene_keys)

    def _get_gene_keys_from_adata(self, adata, auto_convert_symbol=True):
        """获取基因标识符，优先使用 Ensembl ID
        
        Args:
            adata: AnnData 对象
            auto_convert_symbol: 如果基因是符号而非 Ensembl ID，是否自动转换
        
        Returns:
            基因标识符列表
        """
        # Prefer var_names if they look like Ensembl IDs.
        var_names = list(map(str, adata.var_names))
        if len(var_names) > 0 and var_names[0].startswith('ENS'):
            return var_names

        # 检查 var.columns 中是否有 Ensembl ID
        for col in ['gene_ids', 'ensembl_id', 'ensembl', 'gene_id']:
            if col in adata.var.columns:
                vals = list(map(str, adata.var[col].tolist()))
                if len(vals) > 0 and vals[0].startswith('ENS'):
                    return vals

        # 如果没有找到 Ensembl ID，尝试转换 gene_name 或 var_names
        # 优先使用 gene_name（如果存在）
        gene_source = None
        gene_list = None
        
        if 'gene_name' in adata.var.columns:
            gene_list = list(map(str, adata.var['gene_name'].tolist()))
            gene_source = 'gene_name'
        else:
            # 如果没有 gene_name，使用 var_names
            gene_list = var_names
            gene_source = 'var_names'
        
        if len(gene_list) > 0:
            # 检查是否已经是 Ensembl ID 格式
            if gene_list[0].startswith('ENS'):
                return gene_list
            
            # 如果是基因符号且允许自动转换
            if auto_convert_symbol:
                print(f"检测到 {gene_source} 为基因符号格式（例如: '{gene_list[0]}'），尝试转换为 Ensembl ID...")
                ensembl_ids = self._symbol_to_ensembl(gene_list)
                # 与其他模型保持一致：过滤掉无效的（'0' 或非 ENS 开头）
                valid_mask = [eid != '0' and str(eid).startswith('ENS') for eid in ensembl_ids]
                valid_count = sum(valid_mask)
                if valid_count > 0:
                    print(f"成功转换 {valid_count}/{len(ensembl_ids)} 个基因符号 ({valid_count/len(ensembl_ids)*100:.1f}%)")
                    # 返回转换后的 Ensembl ID（失败的用 '0' 表示，与其他模型一致）
                    return ensembl_ids
                else:
                    print(f"⚠️  警告: 基因符号转换失败，将使用原始基因名称（可能无法匹配词汇表）")
                    return gene_list
            else:
                print(f"⚠️  警告: 使用基因符号 '{gene_list[0]}' 而非 Ensembl ID，可能无法匹配词汇表")
                return gene_list

        print(f"⚠️  警告: 未找到基因标识符，使用 var_names: {var_names[0] if len(var_names) > 0 else 'N/A'}")
        return var_names

    def _check_data_preprocessing(self, adata):
        """检查数据是否已经预处理过（normalize_total + log1p）"""
        import scipy.sparse as sp
        
        x = adata.X
        if sp.issparse(x):
            x_dense = x.toarray()
        else:
            x_dense = np.asarray(x)
        
        # 检查是否有负数（log1p 后不应该有负数）
        has_negative = np.any(x_dense < 0)
        
        # 检查数值范围（log1p 后的典型范围）
        max_val = np.max(x_dense)
        min_val = np.min(x_dense[x_dense > 0]) if np.any(x_dense > 0) else 0
        
        # 如果最大值很大（>20），可能是 raw counts
        # 如果最小值是负数，肯定已经 log 过了
        # 如果最大值在 0-15 之间，可能是 log1p 后的数据
        is_preprocessed = has_negative or (max_val < 20 and max_val > 0)
        
        return is_preprocessed, has_negative, max_val

    def _check_sparsity(self, x_chunk):
        """检查数据稀疏度"""
        import scipy.sparse as sp
        
        if sp.issparse(x_chunk):
            nnz_per_cell = x_chunk.getnnz(axis=1)
        else:
            nnz_per_cell = np.count_nonzero(x_chunk, axis=1)
        
        mean_nnz = np.mean(nnz_per_cell)
        median_nnz = np.median(nnz_per_cell)
        min_nnz = np.min(nnz_per_cell)
        
        return mean_nnz, median_nnz, min_nnz

    def _tokenize_adata(self, adata, batch_size: int = 64, chunk_size: int = 128, check_overlap=True):
        import scipy.sparse as sp

        gene_to_pos = {g: i for i, g in enumerate(self.gene_ids)}
        adata_gene_keys = self._get_gene_keys_from_adata(adata, auto_convert_symbol=True)
        
        # 检查基因交集比例
        matched_genes = [g for g in adata_gene_keys if g in gene_to_pos]
        overlap_ratio = len(matched_genes) / len(adata_gene_keys) if len(adata_gene_keys) > 0 else 0.0
        
        if check_overlap:
            print(f"\n{'='*60}")
            print(f"基因匹配诊断:")
            print(f"  数据集基因数: {len(adata_gene_keys)}")
            print(f"  匹配的基因数: {len(matched_genes)}")
            print(f"  交集比例: {overlap_ratio:.2%}")
            if overlap_ratio < 0.6:
                print(f"  ⚠️  警告: 基因交集比例过低 ({overlap_ratio:.2%} < 60%)，可能导致效果很差！")
                print(f"  建议: 检查基因标识符格式（应为 Ensembl ID，如 ENSG00000000003）")
            elif overlap_ratio < 0.7:
                print(f"  ⚠️  警告: 基因交集比例较低 ({overlap_ratio:.2%} < 70%)，可能影响效果")
            else:
                print(f"  ✓ 基因交集比例正常")
            print(f"{'='*60}\n")

        col_map = np.full(len(adata_gene_keys), -1, dtype=np.int32)
        for j, g in enumerate(adata_gene_keys):
            col_map[j] = gene_to_pos.get(g, -1)

        x_in = _safe_to_csr(adata.X)
        
        # 检查数据预处理状态
        is_preprocessed, has_negative, max_val = self._check_data_preprocessing(adata)
        if is_preprocessed:
            print(f"⚠️  警告: 检测到数据可能已经预处理过（包含负数或数值范围异常）")
            print(f"  最大值: {max_val:.2f}, 包含负数: {has_negative}")
            print(f"  注意: Nicheformer 内部会再次进行 normalize_total 和 log1p，可能导致双重归一化")
        
        x_full = _remap_csr_columns(x_in, col_map=col_map, out_n_cols=len(self.gene_ids))

        n_cells = x_full.shape[0]
        token_ids = np.zeros((n_cells, self.context_length), dtype=np.int64)
        attn_mask = np.zeros((n_cells, self.context_length), dtype=bool)

        prefix = np.array([self.default_specie_token, self.default_assay_token, self.default_modality_token], dtype=np.int64)

        # 检查第一个 chunk 的稀疏度（仅检查一次）
        first_chunk_checked = False
        log1p_skip_printed = False  # 确保 log1p 跳过提示只打印一次
        
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            x_chunk = x_full[start:end]
            x_chunk = x_chunk.toarray() if sp.issparse(x_chunk) else np.asarray(x_chunk)
            x_chunk = np.nan_to_num(x_chunk)
            
            # 检查稀疏度（仅第一次）
            if not first_chunk_checked:
                mean_nnz, median_nnz, min_nnz = self._check_sparsity(x_chunk)
                if mean_nnz < 50:
                    print(f"⚠️  警告: 数据稀疏度很高（平均每细胞非零基因数: {mean_nnz:.1f}）")
                    print(f"  这可能导致 tokenization 后大部分 token 为 0，影响模型效果")
                    print(f"  建议: 对于极度稀疏的数据，考虑先进行 imputation 或 bin aggregation")
                first_chunk_checked = True
            
            # 检测数据是否已经 log1p 过
            # 如果最大值 < 15 且没有负数，可能是 log1p 后的数据
            is_log1p_already = (max_val < 15 and not has_negative and is_preprocessed)
            
            # === 按官方教程处理：normalize → /mean → tokenize（不做 log1p）===
            
            if is_log1p_already:
                # 数据已经 log1p 过，需要先 expm1 还原
                if not log1p_skip_printed:
                    print(f"检测到数据已 log1p（max_val={max_val:.2f}），执行 expm1 还原")
                    log1p_skip_printed = True
                x_chunk = np.expm1(np.maximum(x_chunk, 0))
            
            # 确保非负
            x_chunk = np.maximum(x_chunk, 0)
            
            # Step 1: normalize to 10000 (官方: sf_normalize)
            x_chunk = _sf_normalize_dense(x_chunk)
            
            # Step 2: 除以 technology_mean (官方: x / tech_mean)
            if self.technology_mean is not None and self.technology_mean.shape[0] == x_chunk.shape[1]:
                safe_mean = np.maximum(self.technology_mean, 1e-6)
                x_chunk = x_chunk / safe_mean.reshape((1, -1))
            
            # Step 3: 不做 log1p！直接 tokenize (这是关键区别)

            gene_tokens = _tokenize_dense_topk(x_chunk, max_len=self.gene_context_length, aux_tokens=self.aux_tokens)

            token_ids[start:end, :3] = prefix.reshape((1, 3))
            token_ids[start:end, 3:] = gene_tokens[:, : (self.context_length - 3)]

            attn_mask[start:end] = token_ids[start:end] != self.vocab['[PAD]']

        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(attn_mask)

    def get_loader(self, data_cfg, train=True):
        self.adata_all = self.read_adata(data_cfg['dataset_name'])

        adata_all = self.adata_all
        _, label = np.unique(np.array(adata_all.obs['celltype']), return_inverse=True)
        adata_all.obs['celltype_id'] = label

        # 对于correction任务，保存batch和celltype标签
        if self.task == "correction":
            from sklearn.preprocessing import LabelEncoder
            # 保存celltype标签
            self.cell_type_labels = label.copy()
            # 提取并保存batch标签
            if 'batch' in adata_all.obs.columns:
                batch_labels = adata_all.obs['batch'].values
                if not hasattr(self, 'batch_encoder') or self.batch_encoder is None:
                    self.batch_encoder = LabelEncoder()
                if len(batch_labels) > 0 and isinstance(batch_labels[0], str):
                    self.batch_labels = self.batch_encoder.fit_transform(batch_labels.astype(str))
                else:
                    self.batch_labels = batch_labels.astype(int)
            else:
                # 如果没有batch信息，创建默认batch
                self.batch_labels = np.zeros(adata_all.shape[0], dtype=int)
                if not hasattr(self, 'batch_encoder') or self.batch_encoder is None:
                    self.batch_encoder = LabelEncoder()
                    self.batch_encoder.fit(['batch_0'])

        # Keep original expression for downstream tasks
        x_original = adata_all.X.toarray() if hasattr(adata_all.X, 'toarray') else np.asarray(adata_all.X)

        input_ids, attention_mask = self._tokenize_adata(adata_all)

        dataset = _NicheformerSeqDataset(
            input_ids=input_ids,
            attention_mask=attention_mask,
            original_x=x_original,
            labels=label,
        )

        self.all_loader = DataLoader(
            dataset,
            batch_size=8,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
        )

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
        
        # 对于Nicheformer，需要特殊处理input_ids和attention_mask
        if 'input_ids' in input_dict and 'attention_mask' in input_dict:
            input_ids = input_dict['input_ids'].to(self.device)
            attention_mask = input_dict['attention_mask'].to(self.device)
            labels = input_dict.get('celltype_labels', input_dict.get('label', None))
            if labels is not None:
                labels = labels.to(self.device) if isinstance(labels, torch.Tensor) else labels
            
            # 获取原始表达量
            raw_expr = input_dict.get('original', None)
            if raw_expr is None:
                raw_expr = input_dict.get('cell', None)
            
            with torch.no_grad():
                if hasattr(self.model, 'get_embeddings'):
                    cell_emb = self.model.get_embeddings(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        layer=-1,
                        with_context=False,
                    )
                else:
                    out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    if isinstance(out, (tuple, list)):
                        hidden = out[0]
                    else:
                        hidden = out.last_hidden_state
                    hidden = hidden[:, 3:, :].mean(dim=1)
                    cell_emb = hidden
            
            if is_annotation_mode:
                logit = self.forward_annotation(cell_emb)
                return logit, labels, cell_emb
            else:
                return raw_expr, cell_emb, labels
        else:
            return super().forward(input_dict)

    def forward_annotation(self, cell_emb):
        """注释任务前向传播"""
        logit = self.classify(cell_emb)
        return logit

    def forward_reconstruction(self, cell_emb):
        """重建任务前向传播"""
        pred = self.restruct(cell_emb)
        return pred

    def forward_perturbation(self, ctrl_emb, pert_id, ctrl_expr):
        """扰动任务前向传播"""
        delta_expr = self.pert_decoder(ctrl_emb, pert_id)
        pred_expr = ctrl_expr + delta_expr
        return pred_expr

    def full_finetuning_annotation(self, cfgs):
        """重写 full_finetuning_annotation 以适配 Nicheformer"""
        print("start full finetuning annotation")
        
        self._full_finetuning_mode = True
        
        result = super().full_finetuning_annotation(cfgs)
        
        self._full_finetuning_mode = False
        
        return result
