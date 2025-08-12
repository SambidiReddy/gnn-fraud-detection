import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv

class RGCNNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_relations, num_layers=2, dropout=0.3, num_classes=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(RGCNConv(in_dim, hidden_dim, num_relations))
        for _ in range(num_layers - 1):
            self.layers.append(RGCNConv(hidden_dim, hidden_dim, num_relations))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, edge_type):
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
            x = torch.relu(x)
            x = self.dropout(x)
        return self.out(x)
