import os
import scanpy as sc
import copy
import gc
import json

import shutil
import sys
import time
import traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm
import scipy.sparse
from scipy.sparse import issparse
import scanpy as sc
import pandas as pd
import pickle

from sklearn.decomposition import PCA
import harmonypy as hm
from scipy import sparse
import scvi
import umap
import torch.optim as optim
import anndata as ad
from scib import metrics as scib
import wandb

from .base_model import BaseModel
from .task_head import Decoder, PerturbDecoder, Pooler_classify


class PCA_model(BaseModel):
    
    def __init__(self, *args, **kwargs):
        super(PCA_model, self).__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_network(self, model_cfg):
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
        self.adata_all = self.read_adata(data_cfg["dataset_name"])
        
        if train:
            adata_all = self.adata_all
            X_all = self.inputs_pretreament(adata_all)
            _, label_all = np.unique(np.array(adata_all.obs['celltype']), return_inverse=True)
            label_all = torch.from_numpy(label_all)

            self.model = PCA(n_components=256)
            self.model.fit(X_all)
            
            self.all_loader = [{
                "input": X_all,
                "label": label_all,
                "original": self.to_tensor(adata_all),
                "cell_id": range(adata_all.shape[0])
            }]

    def embedding(self, X):
        cell_emb = self.model.transform(X)
        return cell_emb

    def to_tensor(self, adata):
        X = adata.X
        if scipy.sparse.issparse(X):
            X = X.toarray()
        return torch.tensor(X)

    def inputs_pretreament(self, data):
        if scipy.sparse.issparse(data.X):
            X = data.X.toarray()
        else:
            X = data.X
        return X

    def forward(self, data_list):
        X = data_list["input"]
        label = torch.tensor(data_list["label"], dtype=torch.long).to(self.device)

        cell_emb = self.embedding(X)
        cell_emb_tensor = torch.tensor(cell_emb, dtype=torch.float32).to(self.device)
        return X, cell_emb_tensor, label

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

class UMAP(BaseModel):
    
    def __init__(self, *args, **kwargs):
        super(UMAP, self).__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_network(self, model_cfg):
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
        self.adata_all = self.read_adata(data_cfg["dataset_name"])

        if train:
            adata_all = self.adata_all
            X_all = self.inputs_pretreament(adata_all)
            _, label_all = np.unique(np.array(adata_all.obs['celltype']), return_inverse=True)
            label_all = torch.from_numpy(label_all)

            self.model = umap.UMAP(n_components=256)
            self.model.fit(X_all)
            
            self.all_loader = [{
                "input": X_all,
                "label": label_all,
                "original": self.to_tensor(adata_all),
                "cell_id": range(adata_all.shape[0])
            }]

    def embedding(self, X):
        cell_emb = self.model.transform(X)
        return cell_emb

    def to_tensor(self, adata):
        X = adata.X
        if scipy.sparse.issparse(X):
            X = X.toarray()
        return torch.tensor(X)

    def inputs_pretreament(self, data):
        if scipy.sparse.issparse(data.X):
            X = data.X.toarray()
        else:
            X = data.X
        return X

    def forward(self, data_list):
        X = data_list["input"]
        label = torch.tensor(data_list["label"], dtype=torch.long).to(self.device)

        cell_emb = self.embedding(X)
        cell_emb_tensor = torch.tensor(cell_emb, dtype=torch.float32).to(self.device)
        return X, cell_emb_tensor, label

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

class scVI(BaseModel):
    
    def __init__(self, *args, **kwargs):
        super(scVI, self).__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_network(self, model_cfg):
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
        self.adata_all = self.read_adata(data_cfg["dataset_name"])

        if train:
            adata_all = self.adata_all
            adata_all = self.inputs_pretreament(adata_all)
            _, label_all = np.unique(np.array(adata_all.obs['celltype']), return_inverse=True)
            label_all = torch.from_numpy(label_all)

            scvi.model.SCVI.setup_anndata(adata_all, layer="counts")
            self.model = scvi.model.SCVI(adata_all, n_layers=2, n_latent=256, gene_likelihood="nb")
            self.model.train()
            emb_all = self.embedding(self.model, adata_all)
            
            self.all_loader = [{
                "input": emb_all,
                "label": label_all,
                "original": self.to_tensor(adata_all),
                "cell_id": range(adata_all.shape[0])
            }]

    def embedding(self, model, adata):
        cell_emb = model.get_latent_representation(adata)
        return cell_emb

    def to_tensor(self, adata):
        X = adata.X
        if scipy.sparse.issparse(X):
            X = X.toarray()
        return torch.tensor(X)

    def inputs_pretreament(self, adata):
        adata.layers["counts"] = adata.X
        scvi.model.SCVI.setup_anndata(adata, layer="counts")
        return adata

    def forward(self, data_list):
        X = data_list["input"]
        label = torch.tensor(data_list["label"], dtype=torch.long).to(self.device)

        cell_emb_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        return data_list['original'], cell_emb_tensor, label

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