import os, hydra, torch, numpy as np
from omegaconf import DictConfig
from torch.nn.functional import softmax
from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet
from src.models.gnn_gat import GatNet
from src.training.metrics import ap_score, rocauc, precision_recall_at_k

@hydra.main(config_path="../configs", config_name="default", version_base=None)
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pyg_graph(cfg.dataset.path).to(device)

    # Load checkpoint
    ckpt_path = hydra.utils.get_original_cwd() + "/artifacts/best.ckpt"
    ckpt = torch.load(ckpt_path, map_location=device)
    in_dim = data.x.size(1)
    if ckpt["cfg"]["model"]["name"] == "sage":
        model = SageNet(in_dim, ckpt["cfg"]["model"]["hidden_dim"], ckpt["cfg"]["model"]["num_layers"], ckpt["cfg"]["model"]["dropout"])
    else:
        model = GatNet(in_dim, ckpt["cfg"]["model"]["hidden_dim"], 4, ckpt["cfg"]["model"]["num_layers"], ckpt["cfg"]["model"]["dropout"])
    model.load_state_dict(ckpt["state_dict"]); model.to(device); model.eval()

    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = softmax(logits, dim=1)[:,1].detach().cpu().numpy()
        y = data.y.detach().cpu().numpy()

    ap = ap_score(y[data.test_mask.cpu().numpy()], probs[data.test_mask.cpu().numpy()])
    roc = rocauc(y[data.test_mask.cpu().numpy()], probs[data.test_mask.cpu().numpy()])
    p1, r1 = precision_recall_at_k(y, probs, k=0.01)

    print(f"Test AP: {ap:.4f} | Test ROC: {roc:.4f} | P@1%: {p1:.3f} | R@1%: {r1:.3f}")

if __name__ == "__main__":
    main()
