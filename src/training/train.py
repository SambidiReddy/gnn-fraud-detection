import os, hydra, torch, numpy as np
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torch_geometric.loader import NeighborLoader
from torch.nn.functional import cross_entropy, softmax
from sklearn.utils.class_weight import compute_class_weight

from src.data.loaders import load_pyg_graph
from src.models.gnn_sage import SageNet
from src.models.gnn_gat import GatNet
from src.training.metrics import ap_score, rocauc

@hydra.main(config_path="../configs", config_name="default", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    data = load_pyg_graph(cfg.dataset.path)
    in_dim = data.x.size(1)

    if cfg.model.name == "sage":
        model = SageNet(in_dim, cfg.model.hidden_dim, cfg.model.num_layers, cfg.model.dropout)
    elif cfg.model.name == "gat":
        model = GatNet(in_dim, cfg.model.hidden_dim, 4, cfg.model.num_layers, cfg.model.dropout)
    else:
        raise ValueError("Unknown model")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device); data = data.to(device)

    # Class weights for imbalance (only on labeled nodes: y>=0)
    labeled = data.y >= 0
    y_labeled = data.y[labeled].cpu().numpy()
    classes = np.array([0,1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_labeled)
    w_pos = float(cfg.train.class_weight_pos) if cfg.train.class_weight_pos else float(weights[1]/weights[0])
    class_weights = torch.tensor([1.0, w_pos], dtype=torch.float, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    best_ap = -1.0
    patience = cfg.train.early_stop_patience
    bad = 0

    for epoch in range(1, cfg.train.max_epochs+1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = cross_entropy(logits[data.train_mask], data.y[data.train_mask], weight=class_weights)
        loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            probs = softmax(logits, dim=1)[:,1].detach().cpu().numpy()
            y = data.y.detach().cpu().numpy()
            ap = ap_score(y[data.val_mask].numpy() if hasattr(y, "numpy") else y[data.val_mask], probs[data.val_mask.cpu().numpy()])
            roc = rocauc(y[data.val_mask], probs[data.val_mask.cpu().numpy()])
        print(f"Epoch {epoch:03d} | loss {loss.item():.4f} | val AP {ap:.4f} | val ROC {roc:.4f}")

        if ap > best_ap:
            best_ap = ap; bad = 0
            os.makedirs(cfg.out.ckpt_dir, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "cfg": dict(cfg)}, os.path.join(cfg.out.ckpt_dir, "best.ckpt"))
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    print(f"Best val AP: {best_ap:.4f} | checkpoint saved to {cfg.out.ckpt_dir}/best.ckpt")

if __name__ == "__main__":
    main()
