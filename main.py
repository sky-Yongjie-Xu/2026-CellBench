import os
import argparse
import torch
import torch.nn as nn
import wandb
import traceback
from bio.utils import config_loader, get_ddp_module, init_seeds, params_count
import umap
import matplotlib.pyplot as plt
import numpy as np
import sys
import pickle


parser = argparse.ArgumentParser(description='Main program for opengait.')
parser.add_argument('--local-rank', type=int, default=0,
                    help="passed by torch.distributed.launch module")
parser.add_argument('--cfgs', type=str,
                    default='/usr/data/yongjie/configs/scmulan.yaml', help="path of config file") ##### 方法
parser.add_argument('--phase', default='adapter_finetuning',
                    choices=['adapter_finetuning', 'full_finetuning'], help="choose train or test phase") ##### 微调
parser.add_argument('--task', default='correction', type=str, help="embedding_extraction, clustering, annotation, reconstruction, perturbation, correction") ##### 任务
parser.add_argument('--topk', default=1, type=int)
parser.add_argument('--seed', default=41, type=int)
parser.add_argument('--hvg', default=3000, type=int)
parser.add_argument('--dataset_name', default='rgc', type=str, help="rgc, norman, replogleK562, replogleRPE1") ##### 数据
parser.add_argument('--gpu', default=3, type=int, help="gpu id")
parser.add_argument('--log_to_file', action='store_true',
                    help="log to file, default path is: output/<dataset>/<model>/<save_name>/<logs>/<Datetime>.txt")
parser.add_argument('--iter', default=0, help="iter to restore")
opt = parser.parse_args()


def run_model(cfgs, training):
    from bio import modeling
    model_cfg = cfgs['model_cfg']
    task = model_cfg['tasks']
    Model = getattr(modeling, model_cfg['model'])
    model = Model(cfgs, training)

    if task == "embedding_extraction":
        cell_embs, labels = model.embedding_extraction(cfgs)

    elif task == "clustering":
        cell_embs, labels = model.no_finetuning_cluster(cfgs)

    elif task == "correction":
        cell_embs, labels, batch_labels = model.no_finetuning_correction(cfgs)
        
    elif task == "annotation":
        if training=="adapter_finetuning":
            labels, preds = model.adapter_finetuning_annotation(cfgs)

        elif training=="full_finetuning":
            labels, preds = model.full_finetuning_annotation(cfgs)

    elif task == "reconstruction":
        recon, truth = model.adapter_finetuning_reconstruction(cfgs)

    elif task == "perturbation":
        recon, truth = model.adapter_finetuning_perturbation(cfgs)


def run_vcc_eval(cfgs):
    from cell_eval import MetricsEvaluator

    save_dir = "/usr/storage/yongjie/perturbation_results"

    filename = f"{cfgs['data_cfg']['dataset_name']}_{cfgs['model_cfg']['model']}_seed{cfgs['seed']}_topk{cfgs['topk']}.pkl"
    save_path = os.path.join(save_dir, filename)

    if os.path.exists(save_path):
        with open(save_path, 'rb') as f:
            test_input = pickle.load(f)

    adata_pred = test_input["recon"]
    adata_real = test_input["truth"]

    unique_conditions = adata_real.obs["condition"].unique()
    n_conditions = len(unique_conditions)

    if n_conditions > 500:
        non_ctrl_perturbs = sorted([p for p in unique_conditions if p != "ctrl"])
        selected_non_ctrl = non_ctrl_perturbs[:300]

        selected_conditions = ["ctrl"] + selected_non_ctrl
        
        mask = adata_real.obs["condition"].isin(selected_conditions)
        adata_real = adata_real[mask].copy()
        adata_pred = adata_pred[mask].copy()

    evaluator = MetricsEvaluator(
        adata_pred=adata_pred,
        adata_real=adata_real,
        control_pert="ctrl",
        pert_col="condition",
        num_threads=64,
    )

    (results, agg_results) = evaluator.compute(profile="vcc")

    ovelap_at_N = agg_results['overlap_at_N'][2]
    mae = agg_results['mae'][2]
    discrimination_score_l1 = agg_results['discrimination_score_l1'][2]

    dict_metric = {
        "DES"      : ovelap_at_N,
        "MAE"       : mae,
        "PDS"   : discrimination_score_l1
    }

    wandb.log(dict_metric)


if __name__ == '__main__':

    cfgs = config_loader(opt.cfgs)
    cfgs['topk'] = opt.topk
    cfgs['seed'] = opt.seed

    if opt.task is not None:
        cfgs['model_cfg']['tasks'] = opt.task
    if opt.dataset_name is not None:
        cfgs['data_cfg']['dataset_name'] = opt.dataset_name

    wandb.init(
        project="single_cell_foundation_model_benchmark",
        config=cfgs, 
        name=cfgs['data_cfg']['dataset_name'] + "_" + cfgs['model_cfg']["model"] + f"_top{cfgs['topk']}_{cfgs['seed']}",
        save_code=False,
        settings=wandb.Settings(
            disable_job_creation=True,
            disable_git=True,
            _disable_meta=True,
            disable_code=True,
            program=None
        )
    )
    
    init_seeds(cfgs['seed'])

    if sys.version_info >= (3, 10):
        if cfgs['model_cfg']['tasks'] == "perturbation":
            run_vcc_eval(cfgs)
    else:
        run_model(cfgs, opt.phase)

    wandb.finish()

