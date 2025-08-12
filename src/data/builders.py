"""
Graph builders: functions to construct homogeneous or heterogeneous graphs from CSVs.
Extend to integrate AMLSim/PaySim easily.
"""
import os
import torch
from torch_geometric.data import Data
import pandas as pd

def build_basic_graph(nodes_csv, edges_csv, labels_csv, out_path):
    nodes = pd.read_csv(nodes_csv)
    edges = pd.read_csv(edges_csv)
    labels = pd.read_csv(labels_csv)

    id_map = {nid: i for i, nid in enumerate(nodes['id'])}
    src = edges['src'].map(id_map).to_numpy()
    dst = edges['dst'].map(id_map).to_numpy()
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    feat_cols = [c for c in nodes.columns if c.startswith("feat_")]
    x = torch.tensor(nodes[feat_cols].to_numpy(), dtype=torch.float)

    y = torch.full((len(nodes),), -1, dtype=torch.long)
    label_map = dict(zip(labels['node_id'], labels['is_fraud']))
    for nid, idx in id_map.items():
        if nid in label_map:
            y[idx] = int(label_map[nid])

    # Random masks
    n = len(nodes)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    train_mask[: int(0.7 * n)] = True
    val_mask[int(0.7 * n): int(0.85 * n)] = True
    test_mask[int(0.85 * n):] = True

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(data, out_path)
    print(f"Graph saved to {out_path}")
