##### 模型加载模块
import os
import json
import torch
import torch.nn as nn
from torch import optim
from scgpt.model import TransformerModel
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from .task_head import Decoder, PerturbDecoder, Pooler_classify

def ensembl_to_symbol(gene_list):
    import mygene
    mg = mygene.MyGeneInfo()
    return mg.querymany(gene_list, scopes='ensembl.gene', fields='symbol', as_dataframe=True,
                 species='human').reset_index().drop_duplicates(subset='query')['symbol'].fillna('0').tolist()

class ModelLoader:
    @staticmethod
    def load_pretrained_model(model_dir, cell_type_num):
        """加载预训练的scGPT模型"""
        # 加载模型配置
        with open(os.path.join(model_dir, "args.json"), "r") as f:
            model_configs = json.load(f)
        
        # 初始化词汇表
        vocab = GeneVocab.from_file(os.path.join(model_dir, "vocab.json"))
        for token in ["<pad>", "<cls>", "<eoc>"]:
            if token not in vocab:
                vocab.append_token(token)
        
        # 创建模型
        model = TransformerModel(
            len(vocab),  # ntokens
            model_configs["embsize"],  # embsize
            model_configs["nheads"],  # nhead
            model_configs["d_hid"],  # d_hid
            model_configs["nlayers"],  # nlayers
            nlayers_cls=3,
            n_cls=cell_type_num,
            vocab=vocab,
            dropout=0.2,
            pad_token="<pad>",
            pad_value=-2,
            do_mvc=False,
            do_dab=False,
            use_batch_labels=True,
            num_batch_labels=2,
            domain_spec_batchnorm=True,
            input_emb_style="continuous",
            n_input_bins=51,
            cell_emb_style="cls",
            mvc_decoder_style="inner product",
            ecs_threshold=0.0,
            explicit_zero_prob=False,
            use_fast_transformer=True,
            fast_transformer_backend="flash",
            pre_norm=False,
        )
        
        model_file = os.path.join(model_dir, "best_model.pt")
        try:
            model.load_state_dict(torch.load(model_file))
        except:
            model_dict = model.state_dict()
            pretrained_dict = torch.load(model_file)
            pretrained_dict = {
                k: v for k, v in pretrained_dict.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
        
        return model, vocab


##### 数据预处理模块
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import issparse
import scanpy as sc
from scgpt.preprocess import Preprocessor

class DataPreprocessor:
    def __init__(self, vocab):
        self.vocab = vocab
        self.preprocessor = Preprocessor(
            use_key="X",
            filter_gene_by_counts=False,
            filter_cell_by_counts=False,
            normalize_total=1e4,
            result_normed_key="X_normed",
            log1p=False,
            result_log1p_key="X_log1p",
            subset_hvg=False,
            hvg_flavor="cell_ranger",
            binning=51,
            result_binned_key="X_binned",
        )

    def process_adata(self, adata):
        """预处理AnnData对象"""
        if 'gene_name' not in adata.var.columns:
            adata.var["gene_name"] = adata.var.index.tolist()
        
        try:
            adata.var['gene_name'] = ensembl_to_symbol(adata.var["gene_name"].tolist())
        except Exception as e:
            print(f"基因ID转换失败: {str(e)}，使用原始基因名")
            
        adata.var["id_in_vocab"] = [
            1 if gene in self.vocab else -1 for gene in adata.var["gene_name"]
        ]
        adata = adata[:, adata.var["id_in_vocab"] >= 0]
        
        self.preprocessor(adata, batch_key=None)
        return adata


##### 数据标记化模块
from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value

class DataTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
    
    def prepare_model_input(self, adata):
        """准备模型输入张量"""
        input_layer_key = "X_binned"
        all_counts = (
            adata.layers[input_layer_key].toarray()
            if issparse(adata.layers[input_layer_key])
            else adata.layers[input_layer_key]
        )
        
        celltypes_labels = adata.obs["celltype_id"].values
        batch_ids = adata.obs["batch_id"].values.astype(int)
        genes = adata.var["gene_name"].tolist()
        gene_ids = np.array(self.vocab(genes), dtype=int)

        tokenized = tokenize_and_pad_batch(
            all_counts,
            gene_ids,
            max_len=3001,
            vocab=self.vocab,
            pad_token="<pad>",
            pad_value=-2,
            append_cls=True,
            include_zero_gene=False,
        )
        
        input_values = random_mask_value(
            tokenized["values"],
            mask_ratio=0.0,
            mask_value=-1,
            pad_value=-2,
        )
        
        return {
            "gene_ids": tokenized["genes"],
            "values": input_values,
            "target_values": tokenized["values"],
            "batch_labels": torch.from_numpy(batch_ids).long(),
            "celltype_labels": torch.from_numpy(celltypes_labels).long(),
        }


##### 数据定义模块
from torch.utils.data import Dataset, DataLoader, Subset

class SeqWithOriginalDataset(Dataset):
    """自定义数据集类，包含原始表达矩阵"""
    def __init__(self, data_dict, adata):
        self.data = data_dict
        self.adata = adata
        self.cell_ids = list(range(len(self)))
        
        X = adata.X
        self.original_X = X.toarray().astype("float32") if sp.issparse(X) else X.astype("float32")

    def __len__(self):
        return self.data["gene_ids"].shape[0]

    def __getitem__(self, idx):
        sample = {
            "gene_ids": self.data["gene_ids"][idx],
            "values": self.data["values"][idx],
            "target_values": self.data["target_values"][idx],
            "batch_labels": self.data["batch_labels"][idx],
            "celltype_labels": self.data["celltype_labels"][idx],
            "original": torch.tensor(self.original_X[idx], dtype=torch.float32),
            "cell_id": torch.tensor(self.cell_ids[idx], dtype=torch.long)
        }
        return sample


##### 主类模块
from tqdm import tqdm
import pickle
from .base_model import BaseModel

class scGPT(BaseModel):
    """整合所有模块的主类"""
    
    def __init__(self, *args, **kargs):
        super(scGPT, self).__init__(*args, **kargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def build_network(self, model_cfg):
        """构建模型网络"""
        model_dir = model_cfg.get('ckpt_path', "data_zoo/scGPT/ckpt/human/")
        self.model, self.vocab = ModelLoader.load_pretrained_model(
            model_dir, self.cell_type_num
        )

        self.model = self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

        self.classify = Pooler_classify(512, self.cell_type_num).to(self.device)
        self.optimizer_classify = optim.Adam(self.classify.parameters(), lr=1e-3)
        
        self.restruct = Decoder(512, self.cell_dim_num).to(self.device)
        self.optimizer_restruct = optim.Adam(self.restruct.parameters(), lr=1e-3)
        
        if self.task == "perturbation":
            self.pert_decoder = PerturbDecoder(
                emb_dim=512,
                pert_num=self.pert_num,
                gene_num=self.cell_dim_num,
                pert_emb_dim=128
            ).to(self.device)
            self.optimizer_pert = optim.Adam(self.pert_decoder.parameters(), lr=1e-3)
        
        self.preprocessor = DataPreprocessor(self.vocab)
        self.tokenizer = DataTokenizer(self.vocab)

    def get_loader(self, data_cfg, train=True):
        """获取数据加载器"""
        self.adata_all = self.read_adata(data_cfg["dataset_name"])

        if train:
            adata_all = self.adata_all
            _, label = np.unique(np.array(adata_all.obs['celltype']), return_inverse=True)
            adata_all.obs['celltype_id'] = label
            adata_all.obs["batch_id"] = adata_all.obs["str_batch"] = "1"
            adata_origin = adata_all.copy()
            
            adata_all = self.preprocessor.process_adata(adata_all)
            data_pt = self.tokenizer.prepare_model_input(adata_all)

            dataset = SeqWithOriginalDataset(data_pt, adata_origin)
            self.all_loader = DataLoader(
                dataset,
                batch_size=8,
                shuffle=False,
                drop_last=False,
                pin_memory=True
            )

    def forward(self, data_dict):
        """前向传播"""
        input_gene_ids = data_dict["gene_ids"].to(self.device)
        input_values = data_dict["values"].to(self.device)
        target_values = data_dict["target_values"].to(self.device)
        batch_labels = data_dict["batch_labels"].to(self.device)
        celltype_labels = data_dict["celltype_labels"].to(self.device)
        
        src_key_padding_mask = input_gene_ids.eq(self.vocab["<pad>"])
        output_dict = self.model(
            input_gene_ids,
            input_values,
            src_key_padding_mask=src_key_padding_mask,
            batch_labels=batch_labels,
            CLS=True,
            CCE=False,
            MVC=False,
            ECS=False,
            do_sample=False,
        )
        
        cellemb = output_dict['cell_emb']
        return data_dict["original"], cellemb, celltype_labels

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