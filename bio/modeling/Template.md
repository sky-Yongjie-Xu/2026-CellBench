

```python
# import your neccsary package in bio.modeling.package.moedl_name.
from ..base_model import BaseModel
from ..package.moedl_name.utils import used packages 


# Achieve your model here
class Model_name(BaseModel):
    
    def __init__(self, *args, **kargs):
        super(Model_name, self).__init__(*args, **kargs)
        """
            Name: CellPLM: Pre-training of Cell Language Model Beyond Single Cells
            Paper:
            Github: https://github.com/OmicsML/CellPLM
        """

    def build_network(self, model_cfg):
        self.model = model
    
    def get_loader(self, data_cfg, train=True):
        data_path = data_cfg["data_path"]
        
        adata = sc.read_h5ad(data_path)
        path = self.inputs_pretreament(adata=adata)
            
        collator = DataCollatorForCellClassification()
        dataloader = DataLoader(adata, batch_size=batchsize, collate_fn=collator, shuffle=False)
        return dataloader

    def inputs_pretreament(self, adata):
        # preprocess your data here
        return adata

    def forward(self, data_dict):
        # get embedding from your model
        embedding = self.mode(data_dict["input_ids"])
        return 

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
```

```yaml
data_cfg:
  dataset_name: DARLIN
  data_path: /root/commusim/data/DARLIN/DARLIN.h5ad
  num_workers: 1
  label_fields: ["cell_type"]
  covariate_fields: 
  ensembl_auto_conversion: True
  # dataset_partition: ./datasets/CASIA-B/CASIA-B.json
  # remove_no_gallery: false
  # cache: false
  hvg: 3000
  test_dataset_name: DARLIN

model_cfg:
  model: cellplm
  tasks: ["annotation"]
  pretrain_directory: /root/commusim/data_zoo/CellPLM/ckpt
```