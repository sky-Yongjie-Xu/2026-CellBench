##### 模型加载模块
from transformers import BertConfig, BertModel
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class ModelLoader:
    @staticmethod
    def load_pretrained_model(ckpt_path, proj_dim=256):
        """加载预训练的LangCell模型"""
        model = BertModel.from_pretrained(os.path.join(ckpt_path, 'cell_bert'))
        proj_path = os.path.join(ckpt_path, "cell_proj.bin")
        model.pooler = Pooler(model.config, pretrained_proj=proj_path, proj_dim=proj_dim)
        return model

class Pooler(nn.Module):
    """自定义池化层"""
    def __init__(self, config, pretrained_proj, proj_dim):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, proj_dim)
        self.proj.load_state_dict(torch.load(pretrained_proj))
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pooled_output = hidden_states[:, 0]
        return F.normalize(self.proj(pooled_output), dim=-1)

##### 数据预处理模块
import numpy as np
import scipy.sparse as sp
import pandas as pd
import scanpy as sc
from datasets import load_from_disk
from sklearn.preprocessing import LabelEncoder

class DataPreprocessor:
    @staticmethod
    def preprocess_adata(adata):
        """预处理AnnData对象"""
        if 'gene_name' not in adata.var.columns:
            adata.var["gene_name"] = adata.var.index.tolist()
        adata.obs['n_counts'] = adata.X.sum(axis=1)
        adata.obs['filter_pass'] = (adata.obs['n_counts'] > 0)
        return adata

    @staticmethod
    def preprocess_dataset(dataset):
        """预处理tokenized数据集"""
        if "celltype" not in dataset.column_names:
            for label_name in ["cell_type", "str_labels", "labels"]:
                if label_name in dataset.column_names:
                    dataset = dataset.rename_column(label_name, "celltype")
                    break
        return dataset


##### 数据标记化模块
from .package.langcell.utils import LangCellTranscriptomeTokenizer

class DataTokenizer:
    @staticmethod
    def symbol_to_ensembl(gene_list):
        """基因符号转ENSEMBL ID"""
        import mygene
        mg = mygene.MyGeneInfo()
        return mg.querymany(
            gene_list,
            scopes='symbol',
            fields='ensembl.gene',
            as_dataframe=True,
            species='human'
        ).reset_index().drop_duplicates(
            subset='query'
        )['ensembl.gene'].fillna('0').tolist()
            
    @staticmethod
    def tokenize_data(adata):
        """单细胞数据tokenization"""
        if 'gene_name' not in adata.var.columns:
            adata.var["gene_name"] = adata.var.index.tolist()
            
        if 'gene_ids' not in adata.var.columns:
            try:
                adata.var['gene_ids'] = DataTokenizer.symbol_to_ensembl(adata.var["gene_name"].tolist())
                valid_genes = adata.var[adata.var['gene_ids'].astype(str).str.startswith('ENS', na=False)].index        
                adata = adata[:, valid_genes]
            except Exception as e:
                print(f"基因ID转换失败: {str(e)}")
                adata.var['gene_ids'] = adata.var["gene_name"]
                
        adata.obs['n_counts'] = adata.X.sum(axis=1)
        adata.var['ensembl_id'] = adata.var['gene_ids']
        
        tk = LangCellTranscriptomeTokenizer(dict([(k, k) for k in adata.obs.keys()]), nproc=4)
        tokenized_cells, cell_metadata = tk.tokenize_anndata(adata)
        
        cleaned_metadata = {}
        for key, values in cell_metadata.items():
            cleaned_values = [str(value) if not pd.isna(value) else "" for value in values]
            cleaned_metadata[key] = cleaned_values
            
        tokenized_dataset = tk.create_dataset(tokenized_cells, cleaned_metadata)
        return tokenized_dataset

##### 数据定义模块
from torch.utils.data import DataLoader
from .package.langcell.utils import LangCellDataCollatorForCellClassification as DataCollatorForCellClassification

class CollatorWithExpr(DataCollatorForCellClassification):
    """支持表达矩阵的DataCollator"""
    def __call__(self, features):
        expression_matrix = torch.stack([
            torch.tensor(f.pop("expression_matrix"), dtype=torch.float32)
            for f in features
        ])
        
        cell_ids = torch.tensor([int(f.pop("cell_id")) for f in features])
        
        batch = super().__call__(features)
        batch["expression_matrix"] = expression_matrix
        batch["cell_id"] = cell_ids
        return batch

##### 主类模块
from tqdm import tqdm
import torch.optim as optim
from .base_model import BaseModel
from .task_head import Decoder, PerturbDecoder, Pooler_classify

class LangCell(BaseModel):
    """整合所有模块的主类"""
    
    def __init__(self, *args, **kwargs):
        super(LangCell, self).__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def build_network(self, model_cfg):
        """构建模型网络"""
        self.model = ModelLoader.load_pretrained_model(
            ckpt_path=model_cfg['ckpt'],
            proj_dim=256
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        
        self.classify = Pooler_classify(256, self.cell_type_num).to(self.device)
        self.optimizer_classify = optim.Adam(self.classify.parameters(), lr=1e-3)
        
        self.restruct = Decoder(256, self.cell_dim_num).to(self.device)
        self.optimizer_restruct = optim.Adam(self.restruct.parameters(), lr=1e-3)
        
        if self.task == "perturbation":
            self.pert_decoder = PerturbDecoder(
                emb_dim=256,
                pert_num=self.pert_num,
                gene_num=self.cell_dim_num,
                pert_emb_dim=128
            ).to(self.device)
            self.optimizer_pert = optim.Adam(self.pert_decoder.parameters(), lr=1e-3)

    def get_loader(self, data_cfg, train=True):
        """完全内存中的数据处理流程"""
        self.adata_all = self.read_adata(data_cfg["dataset_name"])

        if train:
            adata_all = self.adata_all
            adata_all = DataPreprocessor.preprocess_adata(adata_all)
            
            dataset = DataTokenizer.tokenize_data(adata_all)
            dataset = DataPreprocessor.preprocess_dataset(dataset)
            
            expression_matrix = adata_all.X.toarray() if sp.issparse(adata_all.X) else adata_all.X.copy()
            
            if len(dataset) != expression_matrix.shape[0]:
                if len(dataset) < expression_matrix.shape[0]:
                    expression_matrix = expression_matrix[:len(dataset)]
                else:
                    dataset = dataset.select(range(expression_matrix.shape[0]))

            if "label" not in dataset.column_names:
                types = sorted(list(set(dataset["celltype"])))
                type2num = {t: i for i, t in enumerate(types)}
                dataset = dataset.map(
                    lambda x: {"label": type2num[x["celltype"]]},
                    num_proc=16
                )
            
            dataset = dataset.add_column("expression_matrix", list(expression_matrix.astype(np.float32)))
            if "cell_id" not in dataset.column_names:
                dataset = dataset.add_column("cell_id", list(range(len(dataset))))
            
            keep_cols = {"input_ids", "label", "expression_matrix", "cell_id"}
            dataset = dataset.remove_columns(
                [col for col in dataset.column_names if col not in keep_cols]
            )
            
            data_collator = CollatorWithExpr()
            self.all_loader = DataLoader(
                dataset,
                batch_size=8,
                shuffle=False,
                collate_fn=data_collator,
                pin_memory=True
            )

    def forward(self, data_list):
        """前向传播"""
        input_ids = torch.clamp(
            data_list['input_ids'].to(self.device), 
            min=0, 
            max=self.model.config.vocab_size - 1
        )
        attention_mask = data_list['attention_mask'].to(self.device)
        
        outputs = self.model(input_ids, attention_mask)
        cell_emb = outputs.pooler_output
        label = data_list["labels"].to(self.device)
        return data_list['expression_matrix'], cell_emb, label

    def forward_annotation(self, cell_emb):
        logit = self.classify(cell_emb)
        return logit

    def forward_reconstruction(self, cell_emb):
        pred = self.restruct(cell_emb)
        return pred

    def forward_perturbation(self, ctrl_emb, pert_id, ctrl_expr):
        delta_expr = self.pert_decoder(ctrl_emb, pert_id)
        pred_expr = ctrl_expr + delta_expr
        return pred_expr