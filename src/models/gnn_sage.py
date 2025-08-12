import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

class SageNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.3, num_classes: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden] * num_layers
        for i in range(num_layers):
            self.convs.append(SAGEConv(dims[i], dims[i+1]))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = torch.relu(x)
            x = self.dropout(x)
        logits = self.out(x)
        return logits
