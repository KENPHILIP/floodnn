"""Mini-batch training with Adam, global-norm gradient clipping, early stopping and gradient diagnostics."""
import numpy as np
from sklearn.metrics import average_precision_score
from .cells import SeqModel, Adam, clip_global_norm

def train(model, Xtr, ytr, Xva, yva, epochs=20, batch=128, lr=2e-3, clip=1.0, patience=5, seed=0, verbose=True):
    rng = np.random.default_rng(seed); opt = Adam(model.p, lr=lr)
    if model.task == "classification":
        model.pos_weight = float(min((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), 50.0))   # class weighting (capped)
    best, best_p, bad, hist = -np.inf, None, 0, []
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))               # shuffling WINDOWS inside the training period is allowed; the split itself is chronological
        tl, gn, nb = 0.0, [], 0
        for s in range(0, len(order), batch):
            ix = order[s:s + batch]; out, ctx = model.forward(Xtr[ix])
            l, d = model.loss_and_dout(out, ytr[ix]); g, _, _ = model.backward(d, ctx)
            gn.append(clip_global_norm(g, clip)); opt.step(model.p, g); tl += l; nb += 1
        pv = model.predict(Xva)
        score = average_precision_score(yva, pv) if model.task == "classification" and yva.sum() > 0 else -np.mean((pv - yva) ** 2)
        hist.append(dict(epoch=ep + 1, train_loss=tl / nb, val_score=float(score), grad_norm_mean=float(np.mean(gn)), grad_norm_max=float(np.max(gn))))
        if verbose: print(f"  epoch {ep+1:2d} loss={tl/nb:.4f} val_score={score:.4f} grad(mean/max)={np.mean(gn):.3f}/{np.max(gn):.3f}")
        if score > best + 1e-5: best, best_p, bad = score, {k: v.copy() for k, v in model.p.items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    model.p = best_p; return hist

def gradient_by_timestep(model, X, y):
    """||dL/dh_t|| averaged over a batch: shows how the learning signal decays back through time (Topic 7 diagnostic)."""
    out, ctx = model.forward(X); _, d = model.loss_and_dout(out, y); _, _, hn = model.backward(d, ctx, track_h_grad=True); return hn
