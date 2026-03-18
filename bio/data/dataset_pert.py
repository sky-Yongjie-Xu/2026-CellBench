import os
import scanpy as sc
import numpy as np
import hdf5plugin
from sklearn.metrics.cluster import normalized_mutual_info_score, adjusted_rand_score
from tqdm import tqdm
import pandas as pd
from torch_geometric.data import Data
import torch
import numpy as np
from torch_geometric.data import DataLoader
import os
import scanpy as sc
import networkx as nx
from tqdm import tqdm
import pandas as pd
from scipy.sparse import issparse
from utils import get_similarity_network, GeneSimNetwork
import pickle


def load_gene_relations_from_csv(csv_path):
    gene_relations = {}

    # 使用 pandas 读取 CSV 文件
    df = pd.read_csv(csv_path)

    # 遍历 DataFrame 的每一行
    for index, row in df.iterrows():
        source_gene = row['source']
        target_gene = row['target']
        importance = row['importance']

        # 初始化源基因的列表，如果它还没有被添加到字典中
        if source_gene not in gene_relations:
            gene_relations[source_gene] = []

        # 将 (目标基因, 重要性值) 对添加到对应源基因的列表中
        gene_relations[source_gene].append((target_gene, importance))
    
    return gene_relations

def create_cell_graph(X, y, de_idx, pert, pert_idx=None):

    #pert_feats = np.expand_dims(pert_feats, 0)
    #feature_mat = torch.Tensor(np.concatenate([X, pert_feats])).T
    feature_mat = torch.Tensor(X).T
    
    '''
    pert_feats = np.zeros(len(self.pert_names))
    if pert_idx is not None:
        for p in pert_idx:
            pert_feats[int(np.abs(p))] = 1
    pert_feats = torch.Tensor(pert_feats).T
    '''
    if pert_idx is None:
        pert_idx = [-1]
    # data = Data(x=feature_mat, pert_idx=pert_idx,
    #             y=torch.Tensor(y), de_idx=de_idx, pert=pert)
    # import pdb; pdb.set_trace()
    return Data(x=feature_mat, pert_idx=pert_idx,
                y=torch.Tensor(y), de_idx=de_idx, pert=pert)

def create_cell_graph_dataset(split_adata, pert_category,
                                num_samples=1, pert_names=None):
    """
    Combine cell graphs to create a dataset of cell graphs
    """

    num_de_genes = 20        
    adata_ = split_adata[split_adata.obs['condition'] == pert_category]
    ctrl_adata = split_adata[split_adata.obs['condition'] == 'ctrl']
    if 'rank_genes_groups_cov_all' in adata_.uns:
        de_genes = adata_.uns['rank_genes_groups_cov_all']
        de = True
    else:
        de = False
        num_de_genes = 1
    Xs = []
    ys = []

    # When considering a non-control perturbation
    if pert_category != 'ctrl':
        # Get the indices of applied perturbation
        
        ### A replace of self.get_pert_idx ###
        # pert_idx = self.get_pert_idx(pert_category, adata_)
        pert_idx = None
        try:
            pert_idx = [np.where(p == pert_names)[0][0]
                    for p in pert_category.split('+')
                    if p != 'ctrl']
        except:
            print(pert_category)
            pert_idx = None
        ### ****************************** ###

        # Store list of genes that are most differentially expressed for testing
        pert_de_category = adata_.obs['condition_name'][0]
        if de:
            de_idx = np.where(adata_.var_names.isin(
            np.array(de_genes[pert_de_category][:num_de_genes])))[0]
        else:
            de_idx = [-1] * num_de_genes
        for cell_z in adata_.X:
            # Use samples from control as basal expression
            ctrl_samples = ctrl_adata[np.random.randint(0,
                                    len(ctrl_adata), num_samples), :]
            ctrl_obs_counts = ctrl_samples.obs['total_count']
            for ic, c in enumerate(ctrl_samples.X):
                ipert_total_count = np.array([[float(ctrl_obs_counts[ic])]])
                comb = np.append(c.toarray(), ipert_total_count,axis=1)
                Xs.append(comb)
                ys.append(cell_z)

    # When considering a control perturbation
    else:
        pert_idx = None
        de_idx = [-1] * num_de_genes
        ctrl_obs_counts = adata_.obs['total_count']
        for ic, cell_z in enumerate(adata_.X):
            ipert_total_count = np.array([[float(ctrl_obs_counts[ic])]])
            comb = np.append(cell_z.toarray(), ipert_total_count,axis=1)
            Xs.append(comb)
            ys.append(cell_z)
    # import pdb; pdb.set_trace()
    # Create cell graphs
    cell_graphs = []
    for X, y in zip(Xs, ys):
        cell_graphs.append(create_cell_graph(X, y.toarray(), de_idx, pert_category, pert_idx))
    return cell_graphs

def parse_single_pert(i):
    a = i.split('+')[0]
    b = i.split('+')[1]
    if a == 'ctrl':
        pert = b
    else:
        pert = a
    return pert

def parse_combo_pert(i):
    return i.split('+')[0], i.split('+')[1]

def parse_any_pert(p):
    if ('ctrl' in p) and (p != 'ctrl'):
        return [parse_single_pert(p)]
    elif 'ctrl' not in p:
        out = parse_combo_pert(p)
        return [out[0], out[1]]

def get_perts_from_genes(genes, pert_list, type_='both'):
    """
    Returns all single/combo/both perturbations that include a gene
    """

    single_perts = [p for p in pert_list if ('ctrl' in p) and (p != 'ctrl')]
    combo_perts = [p for p in pert_list if 'ctrl' not in p]
    
    perts = []
    
    if type_ == 'single':
        pert_candidate_list = single_perts
    elif type_ == 'combo':
        pert_candidate_list = combo_perts
    elif type_ == 'both':
        pert_candidate_list = pert_list
        
    for p in pert_candidate_list:
        for g in genes:
            if g in parse_any_pert(p):
                perts.append(p)
                break
    return perts

def get_genes_from_perts(perts):
    """
    Returns list of genes involved in a given perturbation list
    """

    if type(perts) is str:
        perts = [perts]
    gene_list = [p.split('+') for p in np.unique(perts)]
    gene_list = [item for sublist in gene_list for item in sublist]
    gene_list = [g for g in gene_list if g != 'ctrl']
    return np.unique(gene_list)


def get_simulation_split(pert_list, train_gene_set_size = 0.85, combo_seen2_train_frac = 0.85, seed = 1, test_set_perts = None, only_test_set_perts = False):
        
        unique_pert_genes = get_genes_from_perts(pert_list)
        # import pdb; pdb.set_trace()
        pert_train = []
        pert_test = []
        np.random.seed(seed=seed)
        
        if only_test_set_perts and (test_set_perts is not None):
            ood_genes = np.array(test_set_perts)
            train_gene_candidates = np.setdiff1d(unique_pert_genes, ood_genes)
        else:
            ## a pre-specified list of genes
            train_gene_candidates = np.random.choice(unique_pert_genes,
                                                    int(len(unique_pert_genes) * train_gene_set_size), replace = False)

            if test_set_perts is not None:
                num_overlap = len(np.intersect1d(train_gene_candidates, test_set_perts))
                train_gene_candidates = train_gene_candidates[~np.isin(train_gene_candidates, test_set_perts)]
                ood_genes_exclude_test_set = np.setdiff1d(unique_pert_genes, np.union1d(train_gene_candidates, test_set_perts))
                train_set_addition = np.random.choice(ood_genes_exclude_test_set, num_overlap, replace = False)
                train_gene_candidates = np.concatenate((train_gene_candidates, train_set_addition))
                
            ## ood genes
            ood_genes = np.setdiff1d(unique_pert_genes, train_gene_candidates)                
        
        pert_single_train = get_perts_from_genes(train_gene_candidates, pert_list,'single')
        pert_combo = get_perts_from_genes(train_gene_candidates, pert_list,'combo')
        pert_train.extend(pert_single_train)
        
        ## the combo set with one of them in OOD
        combo_seen1 = [x for x in pert_combo if len([t for t in x.split('+') if
                                     t in train_gene_candidates]) == 1]
        pert_test.extend(combo_seen1)
        
        pert_combo = np.setdiff1d(pert_combo, combo_seen1)
        ## randomly sample the combo seen 2 as a test set, the rest in training set
        np.random.seed(seed=seed)
        pert_combo_train = np.random.choice(pert_combo, int(len(pert_combo) * combo_seen2_train_frac), replace = False)
       
        combo_seen2 = np.setdiff1d(pert_combo, pert_combo_train).tolist()
        pert_test.extend(combo_seen2)
        pert_train.extend(pert_combo_train)
        
        ## unseen single
        unseen_single = get_perts_from_genes(ood_genes, pert_list, 'single')
        combo_ood = get_perts_from_genes(ood_genes, pert_list, 'combo')
        pert_test.extend(unseen_single)
        
        ## here only keeps the seen 0, since seen 1 is tackled above
        combo_seen0 = [x for x in combo_ood if len([t for t in x.split('+') if
                                     t in train_gene_candidates]) == 0]
        pert_test.extend(combo_seen0)
        assert len(combo_seen1) + len(combo_seen0) + len(unseen_single) + len(pert_train) + len(combo_seen2) == len(pert_list)

        return pert_train, pert_test, {'combo_seen0': combo_seen0,
                                       'combo_seen1': combo_seen1,
                                       'combo_seen2': combo_seen2,
                                       'unseen_single': unseen_single}
        


def read_norman(data_cfg):
    np.random.seed(42)  # 你可以选择任意整数作为 seed 值
    root_path = data_cfg["root_path"]
    adata_path = root_path + "/adamson/perturb_processed.h5ad"  # 注意大小写
    adata = sc.read_h5ad(adata_path)
    adata.obs["celltype"] = adata.obs["cell_type"]
    
    if True:
        # Proceses the total conunt of the adata
        if 'counts' in adata.layers:
            X_counts = adata.layers['counts']
        else:
            # 如果没有 counts 层，尝试从归一化的 .X 复原回total Count
            print("Warning: 'counts' not found in adata.layers. Using .X to compute total counts (may not be accurate).")
            X = adata.X
            if issparse(X):
                X_dense = X.toarray()
            else:
                X_dense = X   
            scale_factor = [1e4, 1e6][0]
            X_counts = (np.exp(X_dense) - 1) * scale_factor
            # import pdb; pdb.set_trace()
        total_count = np.array(X_counts.sum(axis=1)).flatten()
        adata.obs["total_count"] = total_count
        # path = root_path + "/norman/go.csv"
        with open('gene2go.pkl', 'rb') as f:
            gene2go = pickle.load(f)
        pert_names = np.unique(list(gene2go.keys()))    
        # import pdb; pdb.set_trace()
        dataset_processed = {}
        for p in tqdm(adata.obs['condition'].unique()):
            # import pdb; pdb.set_trace()
            cell_graph_dataset = create_cell_graph_dataset(adata, p, num_samples=1, pert_names= pert_names)
            dataset_processed[p] = cell_graph_dataset
            
        
        # Spilt the adata according the pertub class
        # all pertub class
        split_type ='simulation' 
        seed=42
        val_size = 0.1
        train_gene_set_size = 0.75 
        combo_seen2_train_frac = 0.75 
        only_test_set_perts = False
        test_perts = None 

        unique_perts = [p for p in adata.obs['condition'].unique() if p != 'ctrl']
        # import pdb; pdb.set_trace()
        
        train, test, test_subgroup = get_simulation_split(unique_perts,
                                                                train_gene_set_size,
                                                                combo_seen2_train_frac, 
                                                                seed, test_perts, only_test_set_perts)
        train, val, val_subgroup = get_simulation_split(train,
                                                                0.9,
                                                                0.9,
                                                                seed)
        train.append('ctrl')
        map_dict = {x: 'train' for x in train}
        map_dict.update({x: 'val' for x in val})
        # if split_type != 'no_test':
        map_dict.update({x: 'test' for x in test})
        map_dict.update({'ctrl': 'train'})
        adata.obs[split_type] = adata.obs['condition'].map(map_dict)
        if split_type == 'simulation':
            adata = adata
            subgroup = {'test_subgroup': test_subgroup, 
                        'val_subgroup': val_subgroup}
        else:
            adata = adata
        # ctrl 
        # the train, valid, test type for the pertub class
        set2conditions = dict(adata.obs.groupby(split_type).agg({'condition': lambda x: x}).condition)
        set2conditions = {i: j.unique().tolist() for i,j in set2conditions.items()} 
        
        
        # get_loader 
        node_map = {x: it for it, x in enumerate(adata.var.gene_name)}
        cell_graphs = {}
        splits = ['train','val','test']
        for i in splits:
            cell_graphs[i] = []
            for p in set2conditions[i]:
                cell_graphs[i].extend(dataset_processed[p])

        print("Creating dataloaders....")
        
        batch_size = 32
        # Set up dataloaders
        train_loader = DataLoader(cell_graphs['train'],
                            batch_size=batch_size, shuffle=True, drop_last = True)
        val_loader = DataLoader(cell_graphs['val'],
                            batch_size=batch_size, shuffle=True)
        
        test_loader = DataLoader(cell_graphs['test'],
                            batch_size=batch_size, shuffle=False)
        dataloader =  { 'train_loader': train_loader,
                        'val_loader': val_loader,
                        'test_loader': test_loader}
        import pdb; pdb.set_trace()
    
    if True:
        # build map
        num_go_gnn_layers = 1
        num_gene_gnn_layers = 1
        decoder_hidden_size = 16
        num_similar_genes_go_graph = 20,
        num_similar_genes_co_express_graph = 20                
        coexpress_threshold = 0.4
        uncertainty = False 
        uncertainty_reg = 1
        direction_lambda = 1e-1
        
        gene_list = adata.var.gene_name.values.tolist()
        pert_list = pert_names.tolist()
        import pdb; pdb.set_trace()
        config = {}
        ## calculating co expression similarity graph
        edge_list = get_similarity_network(network_type = 'co-express', adata = adata, threshold = coexpress_threshold, k = num_similar_genes_co_express_graph, gene_list = gene_list, data_path = "./", data_name = "adamson", split = split_type, seed = 42, train_gene_set_size = train_gene_set_size, set2conditions = set2conditions)
        
        edge_list_2 = get_similarity_network(network_type = 'go', adata = adata, threshold = coexpress_threshold, k = num_similar_genes_co_express_graph, gene_list = gene_list, data_path = "./", data_name = "adamson", split = split_type, seed = 42, train_gene_set_size = train_gene_set_size, set2conditions = set2conditions, gi_go = False, dataset = None)

        sim_network = GeneSimNetwork(edge_list, gene_list, node_map = node_map)
        sim_network_2 = GeneSimNetwork(edge_list_2, gene_list, node_map = node_map)
        config['G_coexpress'] = sim_network.edge_index
        config['G_coexpress_weight'] = sim_network.edge_weight
        
    train_num = adata.shape[0]
    tr = np.random.permutation(train_num)
    train_indices = tr[:int(train_num * 0.8)]
    valid_indices = tr[int(train_num * 0.8):int(train_num*0.9)]
    test_indices = tr[int(train_num * 0.9):]
    
    adata_train = adata[train_indices]
    adata_valid = adata[valid_indices]
    adata_test = adata[test_indices]

    return adata_train, adata_valid, adata_test 
    
def read_adamson(data_cfg):
    np.random.seed(42)  # 你可以选择任意整数作为 seed 值
    root_path = data_cfg["root_path"]
    adata_path = root_path + "/adamson/perturb_processed.h5ad"  # 注意大小写
    adata = sc.read_h5ad(adata_path)
    adata.obs["celltype"] = adata.obs["cell_type"]

    train_num = adata.shape[0]
    tr = np.random.permutation(train_num)
    train_indices = tr[:int(train_num * 0.8)]
    valid_indices = tr[int(train_num * 0.8):int(train_num*0.9)]
    test_indices = tr[int(train_num * 0.9):]
    
    adata_train = adata[train_indices]
    adata_valid = adata[valid_indices]
    adata_test = adata[test_indices]
    return adata_train, adata_valid, adata_test     
 

def read_templte(data_cfg):
    np.random.seed(42)  # 你可以选择任意整数作为 seed 值
    root_path = data_cfg["root_path"]
    adata_path = root_path + "adata.h5ad"  # 注意大小写
    adata = sc.read_h5ad(adata_path)

    train_num = adata.shape[0]
    tr = np.random.permutation(train_num)
    train_indices = tr[:int(train_num * 0.8)]
    valid_indices = tr[int(train_num * 0.8):int(train_num*0.9)]
    test_indices = tr[int(train_num * 0.9):]
    
    adata_train = adata[train_indices]
    adata_valid = adata[valid_indices]
    adata_test = adata[test_indices]

    return adata_train, adata_valid, adata_test 


import os
import pandas as pd



# 示例用法
if __name__ == "__main__":
    data_cfg = {
        "root_path": "/root/commusim/data_zoo/Used_data"
    }

    adata_train, adata_valid, adata_test  = read_norman(data_cfg)
    
    # print("Train data shape:", adata_train.shape)

    # cell_emb, label = input["cell_emb"],input["label"]
    
    # class_num = len(np.unique(label))
    # kmeans = KMeans(n_clusters=class_num, random_state=0).fit(cell_emb)
    # preds = kmeans.labels_
    # cluster_centers = kmeans.cluster_centers_

    # acc_value = cluster_acc(label, preds)
    # acc_nmi = normalized_mutual_info_score(label, preds)
    # acc_ari = adjusted_rand_score(label, preds)
    # node_root = build_tree(cluster_centers, preds)

    # zzl_leaves = node_root.list_all_leaf()
    # ind_samples_of_leaves = [
    #     [zzl_leaves[i], np.where(preds == i)[0]] for i in range(len(zzl_leaves))
    # ]

    # dp = dendrogram_purity(node_root, label, ind_samples_of_leaves)
    # lp = leaf_purity(node_root, label, ind_samples_of_leaves)
    # dict_metric = {
    #     f"acc": acc_value,
    #     f"nmi": acc_nmi,
    #     f"ari": acc_ari,
    #     f"dp": dp,
    #     f"lp": lp
    # }
# glpat-QQBEVaSDAiyitojEqQzu