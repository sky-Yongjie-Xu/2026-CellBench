from .base_model import BaseModel
import numpy as np
import os
import torch
from tqdm import tqdm
from sklearn.cluster import KMeans


class EnhancedBaseModel(BaseModel):
    
    def __init__(self, cfgs, training=True):
        super().__init__(cfgs, training)
        self.save_dirs = {
            'embeddings': os.path.join(self.output_directory, 'embeddings'),
            'results': os.path.join(self.output_directory, 'results'),
            'visualizations': os.path.join(self.output_directory, 'visualizations')
        }
        # 创建保存目录
        for dir_path in self.save_dirs.values():
            os.makedirs(dir_path, exist_ok=True)
    
    def save_embeddings(self, cell_embs, labels, prefix=''):
        """保存细胞嵌入向量和标签"""
        save_path = os.path.join(self.save_dirs['embeddings'], f'{self.output_prefix}_{prefix}')
        np.save(f'{save_path}_cell_embeddings.npy', cell_embs)
        np.save(f'{save_path}_labels.npy', labels)
    
    def save_cluster_results(self, predictions, centers, metrics, prefix=''):
        """保存聚类结果"""
        save_path = os.path.join(self.save_dirs['results'], f'{self.output_prefix}_{prefix}')
        np.save(f'{save_path}_cluster_predictions.npy', predictions)
        np.save(f'{save_path}_cluster_centers.npy', centers)
        np.save(f'{save_path}_cluster_metrics.npy', metrics)
    
    def save_visualization(self, embedding, labels, name):
        """保存可视化结果"""
        save_path = os.path.join(self.save_dirs['visualizations'], f'{self.output_prefix}_{name}')
        np.save(f'{save_path}_umap.npy', embedding)
    
    def zero_shot_cluster(self):
        """增强的零样本聚类方法"""
        # 调用原始的聚类方法
        metrics = super().zero_shot_cluster()
        
        # 获取并保存中间结果
        cell_embs = []
        labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader):
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self(inputs)
                if isinstance(outputs, dict):
                    cell_emb = outputs['cell_emb']
                else:
                    cell_emb = outputs
                cell_embs.append(cell_emb.cpu().numpy())
                labels.append(batch['celltype'].numpy())
        
        cell_embs = np.concatenate(cell_embs, axis=0)
        labels = np.concatenate(labels, axis=0)
        
        # 保存嵌入向量
        self.save_embeddings(cell_embs, labels, 'zero_shot')
        
        return metrics
    
    def mertic(self, input, task):
        """增强的评估指标计算方法"""
        # 调用原始的评估方法
        metrics = super().mertic(input, task)
        
        if task == "cluster":
            cell_emb, label = input["cell_emb"], input["label"]
            class_num = len(np.unique(label))
            kmeans = KMeans(n_clusters=class_num, random_state=0).fit(cell_emb)
            preds = kmeans.labels_
            centers = kmeans.cluster_centers_
            
            # 保存聚类结果
            self.save_cluster_results(preds, centers, metrics, 'cluster')
        
        return metrics 