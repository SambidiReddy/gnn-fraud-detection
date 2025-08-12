import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

def ap_score(y_true, y_prob):
    mask = (y_true >= 0)
    return average_precision_score(y_true[mask], y_prob[mask])

def rocauc(y_true, y_prob):
    mask = (y_true >= 0)
    try:
        return roc_auc_score(y_true[mask], y_prob[mask])
    except ValueError:
        return float("nan")

def precision_recall_at_k(y_true, y_prob, k=0.01):
    mask = (y_true >= 0)
    n = int(max(1, k * mask.sum()))
    idx = np.argsort(-y_prob[mask])[:n]
    y_top = y_true[mask][idx]
    prec = y_top.mean() if len(y_top) else 0.0
    rec = y_top.sum() / max(1, y_true[mask].sum())
    return prec, rec
