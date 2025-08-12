import gradio as gr
import torch
from torch.nn.functional import softmax
from pyvis.network import Network
import tempfile

from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet

CKPT = "artifacts/best.ckpt"
GRAPH = "data/processed/graph.pt"

def visualize_subgraph(data, node_id):
    net = Network(height="500px", width="100%", bgcolor="#222222", font_color="white")
    net.add_node(int(node_id), label=f"Node {node_id}", color="red")
    edges_added = set()
    for eid in range(data.edge_index.size(1)):
        src = int(data.edge_index[0, eid])
        dst = int(data.edge_index[1, eid])
        if src == node_id or dst == node_id:
            if (src, dst) not in edges_added:
                net.add_node(src, label=f"{src}")
                net.add_node(dst, label=f"{dst}")
                net.add_edge(src, dst)
                edges_added.add((src, dst))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.show(tmp.name)
    with open(tmp.name, "r", encoding="utf-8") as f:
        return f.read()

def score_node(node_id):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pyg_graph(GRAPH).to(device)
    ckpt = torch.load(CKPT, map_location=device)
    model = SageNet(data.x.size(1), ckpt['cfg']['model']['hidden_dim'],
                    ckpt['cfg']['model']['num_layers'], ckpt['cfg']['model']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict']); model.eval()
    with torch.no_grad():
        probs = softmax(model(data.x, data.edge_index), dim=1)[:, 1]
        risk = float(probs[int(node_id)].item())
    subgraph_html = visualize_subgraph(data, int(node_id))
    return risk, subgraph_html

with gr.Blocks() as demo:
    gr.Markdown("# Analyst Console – GNN Fraud Detection")
    node_id = gr.Number(label="Account Node ID", value=0, precision=0)
    risk_out = gr.Number(label="Fraud Risk Score")
    graph_html = gr.HTML()
    btn = gr.Button("Score & Visualize")
    btn.click(fn=score_node, inputs=node_id, outputs=[risk_out, graph_html])

if __name__ == "__main__":
    demo.launch()
