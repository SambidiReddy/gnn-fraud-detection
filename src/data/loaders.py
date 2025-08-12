from torch_geometric.data import Data
import torch

def load_pyg_graph(path: str) -> Data:
    data = torch.load(path)
    assert isinstance(data, Data), "Expected torch_geometric.data.Data"
    return data
