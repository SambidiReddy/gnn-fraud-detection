import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class GatNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, heads: int = 4, num_layers: int = 2, dropout: float = 0.3, num_classes: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GATConv(in_dim, hidden, heads=heads, dropout=dropout))
        for _ in range(num_layers-1):
            self.layers.append(GATConv(hidden*heads, hidden, heads=1, dropout=dropout))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
            x = torch.relu(x)
            x = self.dropout(x)
        logits = self.out(x)
        return logits
