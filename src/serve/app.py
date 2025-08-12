import os, torch
from fastapi import FastAPI
from torch.nn.functional import softmax
from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet
from src.serve.schemas import ScoreAccountRequest, ScoreResponse

CKPT = os.getenv("CKPT_PATH", "artifacts/best.ckpt")
GRAPH = os.getenv("GRAPH_PT", "data/processed/graph.pt")
THRESH = float(os.getenv("THRESHOLD", "0.5"))

app = FastAPI(title="GNN Fraud Scoring API")

def _load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pyg_graph(GRAPH).to(device)
    ckpt = torch.load(CKPT, map_location=device)
    in_dim = data.x.size(1)
    model = SageNet(in_dim, ckpt['cfg']['model']['hidden_dim'], ckpt['cfg']['model']['num_layers'], ckpt['cfg']['model']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict']); model.eval()
    return model, data, device

model, data, device = _load()

@app.post("/score-account", response_model=ScoreResponse)
def score_account(req: ScoreAccountRequest):
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = softmax(logits, dim=1)[:,1]
        p = float(probs[req.account_id].item())
        decision = "flag" if p >= THRESH else "approve"
    return ScoreResponse(risk=p, threshold=THRESH, decision=decision, top_factors=[])
