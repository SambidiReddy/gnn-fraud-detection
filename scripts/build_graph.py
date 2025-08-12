#!/usr/bin/env python
import argparse, os, pandas as pd, torch
from torch_geometric.data import Data
import numpy as np

def build(in_dir, out_pt):
    nodes = pd.read_csv(os.path.join(in_dir, "nodes.csv"))
    edges = pd.read_csv(os.path.join(in_dir, "edges.csv"))
    labels = pd.read_csv(os.path.join(in_dir, "labels.csv"))

    # Filter to accounts + merchants for a homogeneous graph first
    acc = nodes[nodes.type=="account"].copy()
    mer = nodes[nodes.type=="merchant"].copy()
    acc["nid"] = range(len(acc))
    mer["nid"] = range(len(acc), len(acc)+len(mer))

    id_map = {r.id: r.nid for r in pd.concat([acc, mer]).itertuples()}

    # Build edge index for transactions A->M
    trx = edges[edges.type=="transaction"].copy()
    trx = trx[trx.src.isin(id_map) & trx.dst.isin(id_map)]
    src = trx.src.map(id_map).to_numpy()
    dst = trx.dst.map(id_map).to_numpy()
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    # Node features (basic numeric)
    feat_cols = ["feat_txn_mean","feat_txn_std","feat_deg_hint"]
    feats_acc = torch.tensor(acc[feat_cols].to_numpy(), dtype=torch.float)
    feats_mer = torch.tensor(mer[feat_cols].to_numpy(), dtype=torch.float)
    x = torch.cat([feats_acc, feats_mer], dim=0)

    # Labels (only for accounts; others = -1)
    y_map = {r.node_id: r.is_fraud for r in labels.itertuples()}
    y = torch.full((x.size(0),), -1, dtype=torch.long)
    for r in acc.itertuples():
        y[int(r.nid)] = int(y_map.get(r.id, 0))

    # Train/val/test masks (temporal split proxy: random here)
    n = x.size(0)
    idx = np.arange(n)
    np.random.shuffle(idx)
    n_train = int(0.7 * n); n_val = int(0.15 * n)
    train_idx = torch.tensor(idx[:n_train]); val_idx = torch.tensor(idx[n_train:n_train+n_val])
    test_idx = torch.tensor(idx[n_train+n_val:])

    train_mask = torch.zeros(n, dtype=torch.bool); train_mask[train_idx] = True
    val_mask = torch.zeros(n, dtype=torch.bool); val_mask[val_idx] = True
    test_mask = torch.zeros(n, dtype=torch.bool); test_mask[test_idx] = True

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(data, out_pt)
    print(f"Saved PyG graph to {out_pt}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_pt", required=True)
    args = ap.parse_args()
    build(args.in_dir, args.out_pt)
