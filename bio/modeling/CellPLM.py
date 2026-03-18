##### 模型加载模块
from torch import nn
import torch
import json
import os
import numpy as np
from .package.cellplm.embedder import OmicsEmbeddingLayer
from .package.cellplm.utils.mask import MaskBuilder, NullMaskBuilder, HiddenMaskBuilder
from .package.cellplm.encoder import setup_encoder
from .package.cellplm.decoder import setup_decoder
from .package.cellplm.latent import LatentModel, PreLatentNorm
from .package.cellplm.latent.adversarial import AdversarialLatentLayer
from .package.cellplm.objective import Objectives
from .package.cellplm.head import setup_head
from .package.cellplm.utils.data import XDict
import ssl
ssl._create_default_https_context = ssl._create_unverified_context 


class ModelLoader:
    @staticmethod
    def load_pretrained_model(config_path, ckpt_path, overwrite_config, num_classes):
        """加载预训练的OmicsFormer模型"""
        with open(config_path, "r") as f:
            config = json.load(f)
        
        # 更新配置
        overwrite_config["out_dim"] = num_classes
        config.update(overwrite_config)
        
        # 创建模型
        model = OmicsFormer(**config)
        
        # 加载预训练权重
        pretrained_model_dict = torch.load(ckpt_path)['model_state_dict']
        model_dict = model.state_dict()
        pretrained_dict = {
            k: v for k, v in pretrained_model_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
        return model

class OmicsFormer(nn.Module):
    """OmicsFormer模型主类"""
    def __init__(self, gene_list, enc_mod, enc_hid, enc_layers, post_latent_dim, dec_mod, dec_hid, dec_layers,
                 out_dim, batch_num=0, dataset_num=0, platform_num=0, mask_type='input', model_dropout=0.1,
                 activation='gelu', norm='layernorm', enc_head=8, mask_node_rate=0.5,
                 mask_feature_rate=0.8, drop_node_rate=0., max_batch_size=2000, cat_dim=None, conti_dim=None,
                 pe_type='sin', cat_pe=True, gene_emb=None, latent_mod='vae', w_li=1., w_en=1., w_ce=1.,
                 head_type=None, dsbn=False, ecs=False, dar=False, input_covariate=False,
                 num_clusters=16, dae=True, lamda=0.5, mask_beta=False, **kwargs):
        super(OmicsFormer, self).__init__()
        
        # 初始化各组件
        self.embedder = OmicsEmbeddingLayer(gene_list, enc_hid, norm, activation, model_dropout,
                                          pe_type, cat_pe, gene_emb, inject_covariate=input_covariate, batch_num=batch_num)
        self.gene_set = set(gene_list)
        self.mask_type = mask_type
        
        # 掩码模型
        if mask_node_rate > 0 and mask_feature_rate > 0:
            if mask_type == 'input':
                self.mask_model = MaskBuilder(mask_node_rate, mask_feature_rate, drop_node_rate, max_batch_size, mask_beta)
            elif mask_type == 'hidden':
                self.mask_model = HiddenMaskBuilder(mask_node_rate, mask_feature_rate, drop_node_rate, max_batch_size)
            else:
                raise NotImplementedError(f"Only support mask_type in ['input', 'hidden'], but got {mask_type}")
        else:
            self.mask_model = NullMaskBuilder(drop_node_rate, max_batch_size)
        
        # 编码器
        self.encoder = setup_encoder(enc_mod, enc_hid, enc_layers, model_dropout, activation, norm, enc_head)
        
        # 潜在空间模型
        self.latent = LatentModel()
        self.latent_mod = latent_mod
        if latent_mod=='vae':
            self.latent.add_layer(type='vae', enc_hid=enc_hid, latent_dim=post_latent_dim)
        elif latent_mod=='ae':
            self.latent.add_layer(type='merge', conti_dim=enc_hid, cat_dim=0, post_latent_dim=post_latent_dim)
        elif latent_mod=='gmvae':
            self.latent.add_layer(type='gmvae', enc_hid=enc_hid, latent_dim=post_latent_dim, batch_num=batch_num,
                                 w_li=w_li, w_en=w_en, w_ce=w_ce, dropout=model_dropout, num_layers=dec_layers,
                                 num_clusters=num_clusters, lamda=lamda)
        elif latent_mod=='split':
            self.latent.add_layer(type='split', enc_hid=enc_hid, latent_dim=None, conti_dim=conti_dim, cat_dim=cat_dim)
            self.latent.add_layer(type='merge', conti_dim=conti_dim, cat_dim=cat_dim, post_latent_dim=post_latent_dim)
        elif latent_mod == 'none':
            post_latent_dim = enc_hid
        else:
            raise NotImplementedError(f'Latent mod "{latent_mod}" is not implemented.')
        
        if latent_mod is not None:
            if dar:
                self.latent.add_layer(type='adversarial', input_dims=np.arange(post_latent_dim), label_key='batch',
                                     discriminator_hidden=64, disc_lr=1e-3,
                                     target_classes=batch_num)
            if ecs:
                self.latent.add_layer(type='ecs')

        # 头部模型
        self.head_type = head_type
        if head_type is not None:
            self.head = setup_head(head_type, post_latent_dim, dec_hid, out_dim, dec_layers,
                                 model_dropout, norm, batch_num=batch_num)
        else:
            self.decoder = setup_decoder(dec_mod, post_latent_dim, dec_hid, out_dim, dec_layers,
                                       model_dropout, norm, batch_num=batch_num, dataset_num=dataset_num, platform_num=platform_num)
            if 'objective' in kwargs:
                self.objective = Objectives([{'type': kwargs['objective']}])
            else:
                if 'nb' in dec_mod:
                    self.objective = Objectives([{'type': 'nb', 'dae': dae}])
                else:
                    self.objective = Objectives([{'type': 'recon'}])

        # 归一化层
        if dsbn:
            self.pre_latent_norm = PreLatentNorm('dsbn', enc_hid, dataset_num)
        else:
            self.pre_latent_norm = PreLatentNorm('ln', enc_hid)

    def forward(self, x_dict, input_gene_list=None, d_iter=False):
        """前向传播"""
        if self.mask_type == 'input':
            x_dict = self.mask_model.apply_mask(x_dict)
        x_dict['h'] = self.embedder(x_dict, input_gene_list)
        if self.mask_type == 'hidden':
            x_dict = self.mask_model.apply_mask(x_dict)
        x_dict['h'] = self.encoder(x_dict)['hidden']
        x_dict['h'] = self.pre_latent_norm(x_dict)
        x_dict['h'], latent_loss = self.latent(x_dict)

        if d_iter:
            return self.latent.d_train(x_dict)
        else:
            if self.head_type is not None:
                out_dict, loss = self.head(x_dict)
                out_dict['latent_loss'] = latent_loss.item() if torch.is_tensor(latent_loss) else latent_loss
                out_dict['target_loss'] = loss.item()
            else:
                out_dict = self.decoder(x_dict)
                loss = latent_loss + self.objective(out_dict, x_dict)
                out_dict['latent_loss'] = latent_loss.item() if torch.is_tensor(latent_loss) else latent_loss
                out_dict['target_loss'] = loss.item() - out_dict['latent_loss']
            return out_dict, loss

    def nondisc_parameters(self):
        """获取非判别器参数"""
        other_params = []
        for pname, p in self.named_parameters():
            if 'discriminator' not in pname:
                other_params += [p]
            else:
                print(pname)
        return other_params

##### 数据预处理模块
import scipy.sparse as sp
import pandas as pd
import scanpy as sc
import warnings
from sklearn.preprocessing import LabelEncoder

class DataPreprocessor:
    @staticmethod
    def preprocess_adata(adata):
        """预处理AnnData对象"""
        adata = adata.copy()
        if 'gene_name' not in adata.var.columns:
            adata.var["gene_name"] = adata.var.index.tolist()
        adata.obs['n_counts'] = adata.X.sum(axis=1)
        adata.obs['filter_pass'] = (adata.obs['n_counts'] > 0)
        return adata

    @staticmethod
    def encode_labels(dataset, label_fields):
        """标签编码"""
        label_encoders = {}
        for field in label_fields:
            le = LabelEncoder()
            le.fit(dataset[field])
            label_encoders[field] = le
        return label_encoders

##### 数据标记化模块
import numpy as np
import pickle
import mygene
from torch.utils.data import Dataset, DataLoader
from .package.cellplm.utils.data import TranscriptomicDataset

class DataTokenizer:
    @staticmethod
    def symbol_to_ensembl(gene_list):
        """将基因符号转换为ENSEMBL ID"""
        mg = mygene.MyGeneInfo()
        return mg.querymany(gene_list, scopes='symbol', fields='ensembl.gene', as_dataframe=True,
                     species='human').reset_index().drop_duplicates(subset='query')['ensembl.gene'].fillna('0').tolist()

    @staticmethod
    def tokenize_data(adata, hvg, covariate_fields, ensembl_auto_conversion, gene_set):
        """预处理单细胞数据"""
        adata = adata.copy()
        
        # 基因ID转换
        if not adata.var.index.isin(gene_set).any():
            if ensembl_auto_conversion:
                print('Automatically converting gene symbols to ensembl ids...')
                adata.var.index = DataTokenizer.symbol_to_ensembl(adata.var.index.tolist())
                if (adata.var.index == '0').all():
                    raise ValueError('None of AnnData.var.index found in pre-trained gene set.')
                adata.var_names_make_unique()
            else:
                raise ValueError('None of AnnData.var.index found in pre-trained gene set.')
        
        # 高变基因筛选
        if hvg > 0:
            if hvg < adata.shape[1]:
                sc.pp.highly_variable_genes(adata, n_top_genes=hvg, subset=True, flavor='seurat_v3')
            else:
                warnings.warn('HVG number is larger than number of valid genes.')
        
        # 过滤不在预训练基因集中的基因
        adata = adata[:, [x for x in adata.var.index.tolist() if x in gene_set]]
        return adata

##### 数据集包装模块
class _WrapRawX(Dataset):
    """包装原始数据集，添加原始表达矩阵和细胞ID"""
    def __init__(self, inner_ds: Dataset, raw_matrix: np.ndarray):
        """
        inner_ds: TranscriptomicDataset
        raw_matrix: [N_total, G] 的原始表达矩阵（dense）
        """
        self.inner = inner_ds
        self.raw_X = raw_matrix

        # 将 raw_matrix 拆分为按 batch 分块的 tensor
        self.batch_sizes = [x.shape[0] for x in inner_ds.seq_list]
        self.cell_ids = []
        curr = 0
        for size in self.batch_sizes:
            self.cell_ids.append(torch.arange(curr, curr + size))
            curr += size

        # 按 batch 拆分 raw_X
        self.raw_X_split = np.split(self.raw_X, np.cumsum(self.batch_sizes)[:-1], axis=0)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        sample = self.inner[idx]  # 原始 batch sample
        x_raw_batch = self.raw_X_split[idx]  # shape [B, G]
        cell_ids_batch = self.cell_ids[idx]  # shape [B]

        sample["original"] = torch.tensor(x_raw_batch, dtype=torch.float32)
        sample["cell_id"] = cell_ids_batch

        return sample

##### 主类模块
from tqdm import tqdm
from torch.utils.data import Subset
from .base_model import BaseModel
from .task_head import Decoder, PerturbDecoder, Pooler_classify
import torch.optim as optim

class CellPLM(BaseModel):
    """整合所有模块的主类"""
    
    def __init__(self, *args, **kargs):
        super(CellPLM, self).__init__(*args, **kargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def build_network(self, model_cfg):
        """构建模型网络"""
        pretrain_prefix = model_cfg["pretrain_prefix"]
        overwrite_config = model_cfg["overwrite_config"]
        self.head_type = overwrite_config["head_type"]
        pretrain_directory = model_cfg["pretrain_directory"]
        config_path = os.path.join(pretrain_directory, f'{pretrain_prefix}.config.json')
        ckpt_path = os.path.join(pretrain_directory, f'{pretrain_prefix}.best.ckpt')
        
        self.model = ModelLoader.load_pretrained_model(
            config_path=config_path,
            ckpt_path=ckpt_path,
            overwrite_config=overwrite_config,
            num_classes=self.cell_type_num
        ).to(self.device)
        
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

    def get_loader(self, data_cfg, train=True):
        self.split_field = data_cfg["split_field"]
        self.label_fields = data_cfg["label_fields"]
        self.all_split = data_cfg["spilt_name"][3]
        self.hvg = data_cfg['hvg']
        self.covariate_fields = data_cfg["covariate_fields"]
        self.ensembl_auto_conversion = data_cfg["ensembl_auto_conversion"]

        self.adata_all = self.read_adata(data_cfg["dataset_name"])
        self.adata_all.obs[self.split_field] = self.all_split

        if train:
            adata_all = self.adata_all
            self.label_encoder = [LabelEncoder().fit(adata_all.obs[l]) for l in self.label_fields]
            self.label_encoder = dict(zip(self.label_fields, self.label_encoder))

            raw_X = adata_all.X
            if sp.issparse(raw_X):
                raw_X = raw_X.toarray().astype(np.float32)
            else:
                raw_X = raw_X.astype(np.float32)

            adata_all = DataTokenizer.tokenize_data(
                adata_all, self.hvg, self.covariate_fields, 
                self.ensembl_auto_conversion, self.model.gene_set
            )
        
            adata_all.obs['batch'] = 1
            dataset = TranscriptomicDataset(
                adata_all, self.split_field, self.covariate_fields, 
                self.label_fields, label_encoders=self.label_encoder
            )
            
            dataset = _WrapRawX(dataset, raw_X)
            self.all_loader = DataLoader(
                dataset, 
                batch_size=None, 
                shuffle=False, 
            )

    def forward(self, data_dict):
        """前向传播"""
        input_dict = data_dict.copy()
        del input_dict['gene_list'], input_dict['split'], input_dict['cell_id']
        if data_dict['split'][0] == 'train':
            input_dict['loss_mask'] = torch.from_numpy((data_dict['split'] == self.train_split).values).bool()
        if data_dict['split'][0] == 'test':
            input_dict['loss_mask'] = torch.from_numpy((data_dict['split'] == self.test_split).values).bool()
        if data_dict['split'][0] == 'all':
            input_dict['loss_mask'] = torch.from_numpy((data_dict['split'] == self.all_split).values).bool()
        input_dict['label'] = input_dict[self.label_fields[0]]
        if input_dict['label'].min() > 0:
            input_dict['label'] = input_dict['label'] - 1

        for k in input_dict:
            input_dict[k] = input_dict[k].to(self.device)
            
        x_dict = XDict(input_dict)
        out_dict, loss = self.model(x_dict, data_dict['gene_list'])
        
        label = out_dict['label'] 
        cell_emb = out_dict['latent']
        return input_dict['original'].cpu(), cell_emb, label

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