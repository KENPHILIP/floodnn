import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p): return float(np.mean(np.abs(y - p)))

def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.nanargmax(f1[:-1])]) if len(th) else 0.5

def classification_report(y, p, thr):
    yh = (p >= thr).astype(int); tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    pre = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * pre * rec / max(pre + rec, 1e-12)
    out = dict(threshold=thr, precision=pre, recall=rec, f1=f1, csi=tp / max(tp + fp + fn, 1), brier=float(np.mean((p - y) ** 2)), n_pos=int(y.sum()), n=int(len(y)))
    out["pr_auc"] = float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")
    out["roc_auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return out
