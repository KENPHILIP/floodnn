"""PyTorch training script (same pipeline as the NumPy reference): time-respecting split, train-only scaling,
gradient clipping, Adam, early stopping on validation PR-AUC. NOT RUN in the authoring environment.
Usage: python torch_impl/train_torch.py --csv data/mathare_hourly_rain.csv --cell lstm --H 6 --L 48 --hidden 32"""
import sys, argparse, json, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "src"); sys.path.insert(0, "torch_impl")
from sklearn.metrics import average_precision_score
from floodrnn.data import *; from floodrnn.metrics import *; from cells_torch import SeqNet
ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--cell", default="lstm"); ap.add_argument("--H", type=int, default=6); ap.add_argument("--L", type=int, default=48)
ap.add_argument("--hidden", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--train_end", default="2021-12-31 23:00"); ap.add_argument("--val_end", default="2023-12-31 23:00"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
df = load_series(a.csv); F = build_features(df); X = F.values; tr, va, te = time_split(df.index, a.train_end, a.val_end)
theta = calibrate_threshold(df["rain_mm"].values[tr], a.H, q=0.99); acc = future_accumulation(df["rain_mm"].values, a.H); y = (acc >= theta).astype(np.float32); ok = ~np.isnan(acc)
Xs = Scaler().fit(X[tr]).transform(X).astype(np.float32); W = {k: make_windows(Xs, y, a.L, np.array([i for i in ix if ok[i]])) for k, ix in (("train", tr), ("val", va), ("test", te))}
net = SeqNet(a.cell, X.shape[1], a.hidden); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
pw = torch.tensor(min((len(W["train"][1]) - W["train"][1].sum()) / max(W["train"][1].sum(), 1), 50.0)); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
T_ = lambda k: (torch.tensor(W[k][0]), torch.tensor(W[k][1]))
Xtr, ytr = T_("train"); Xva, yva = T_("val"); Xte, yte = T_("test"); best, best_state, bad = -1, None, 0
for ep in range(a.epochs):
    net.train(); perm = torch.randperm(len(Xtr))
    for s in range(0, len(perm), 128):
        ix = perm[s:s + 128]; opt.zero_grad(); l = lossf(net(Xtr[ix]), ytr[ix]); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), a.clip); opt.step()
    net.eval()
    with torch.no_grad(): pv = torch.sigmoid(net(Xva)).numpy()
    sc = average_precision_score(yva.numpy(), pv) if yva.sum() > 0 else -1; print(f"epoch {ep+1} val PR-AUC {sc:.4f}")
    if sc > best: best, best_state, bad = sc, {k: v.clone() for k, v in net.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= 6: break
net.load_state_dict(best_state); net.eval()
with torch.no_grad(): pv = torch.sigmoid(net(Xva)).numpy(); pt = torch.sigmoid(net(Xte)).numpy()
thr = best_f1_threshold(yva.numpy(), pv); rep = classification_report(yte.numpy(), pt, thr); rep.update(cell=a.cell, H=a.H, L=a.L, theta_mm=theta); print(json.dumps(rep, indent=1))
