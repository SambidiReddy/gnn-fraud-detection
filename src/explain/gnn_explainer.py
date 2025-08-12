import torch
from torch_geometric.nn import GNNExplainer
from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet

def explain(checkpoint: str, graph_pt: str, node_id: int, num_hops: int = 2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pyg_graph(graph_pt).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    in_dim = data.x.size(1)
    model = SageNet(in_dim, ckpt['cfg']['model']['hidden_dim'], ckpt['cfg']['model']['num_layers'], ckpt['cfg']['model']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict']); model.eval()

    explainer = GNNExplainer(model, epochs=200)
    node_feat_mask, edge_mask = explainer.explain_node(node_id, data.x, data.edge_index)
    return node_feat_mask.detach().cpu().numpy(), edge_mask.detach().cpu().numpy()
