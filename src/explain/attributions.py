import torch
from captum.attr import IntegratedGradients
from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet

def node_attributions(checkpoint: str, graph_pt: str, node_ids):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pyg_graph(graph_pt).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    in_dim = data.x.size(1)
    model = SageNet(in_dim, ckpt['cfg']['model']['hidden_dim'], ckpt['cfg']['model']['num_layers'], ckpt['cfg']['model']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict']); model.eval()

    def forward_func(x):
        return model(x, data.edge_index)

    ig = IntegratedGradients(forward_func)
    x_baseline = torch.zeros_like(data.x)
    attrs = ig.attribute(data.x, baselines=x_baseline, target=1)
    return attrs[node_ids].detach().cpu().numpy()
