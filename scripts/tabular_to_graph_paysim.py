#!/usr/bin/env python
"""
Convert PaySim tabular dataset to a transaction graph for PyTorch Geometric.
PaySim dataset: https://www.kaggle.com/datasets/ealaxi/paysim1
"""
import argparse
import pandas as pd
import torch
from torch_geometric.data import Data
import os

def convert_paysim(csv_path, out_pt, fraud_label=1):
    df = pd.read_csv(csv_path)

    # Create account nodes from 'nameOrig' and 'nameDest'
    accounts = pd.Index(pd.concat([df['nameOrig'], df['nameDest']]).unique(), name="account_id")
    acc_map = {acc: i for i, acc in enumerate(accounts)}

    # Edge index from orig->dest
    src_idx = df['nameOrig'].map(acc_map).to_numpy()
    dst_idx = df['nameDest'].map(acc_map).to_numpy()
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)

    # Edge features: amount, oldbalanceOrg, newbalanceOrig
    edge_feats = torch.tensor(df[['amount', 'oldbalanceOrg', 'newbalanceOrig']].to_numpy(), dtype=torch.float)

    # Node features: initialize zeros (placeholder)
    x = torch.zeros((len(accounts), 3), dtype=torch.float)

    # Labels: fraud = 1, else 0
    y = torch.zeros(len(accounts), dtype=torch.long)
    fraud_accounts = set(df.loc[df['isFraud'] == fraud_label, 'nameOrig']).union(
        df.loc[df['isFraud'] == fraud_label, 'nameDest']
    )
    for acc in fraud_accounts:
        y[acc_map[acc]] = 1

    # Masks
    n = len(accounts)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[: int(0.7 * n)] = True
    val_mask[int(0.7 * n): int(0.85 * n)] = True
    test_mask[int(0.85 * n):] = True

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_feats,
                y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(data, out_pt)
    print(f"Saved PaySim graph to {out_pt}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to PaySim CSV")
    ap.add_argument("--out_pt", required=True, help="Output graph .pt file")
    args = ap.parse_args()
    convert_paysim(args.csv, args.out_pt)
