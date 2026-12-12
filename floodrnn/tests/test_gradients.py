"""Numerical gradient check of the hand-derived BPTT for RNN, LSTM and GRU (central differences)."""
import sys, numpy as np
sys.path.insert(0, "src")
from floodrnn.cells import SeqModel

def check(cell, task):
    rng = np.random.default_rng(1)
    m = SeqModel(cell, n_in=3, n_hid=4, task=task, seed=3)
    m.pos_weight = 2.0
    x = rng.standard_normal((5, 7, 3)); y = (rng.random(5) > 0.5).astype(float) if task == "classification" else rng.standard_normal(5)
    out, ctx = m.forward(x); l, dout = m.loss_and_dout(out, y)
    g, dx, _ = m.backward(dout, ctx, want_dx=True)
    worst = 0.0
    eps = 1e-6
    for k, v in m.p.items():
        idx = list(np.ndindex(v.shape)); rng.shuffle(idx)
        for ix in idx[:12]:
            old = v[ix]; v[ix] = old + eps; lp, _ = m.loss_and_dout(m.forward(x, False)[0], y)
            v[ix] = old - eps; lm, _ = m.loss_and_dout(m.forward(x, False)[0], y); v[ix] = old
            num = (lp - lm) / (2 * eps); an = g[k][ix]
            worst = max(worst, min(abs(num - an), abs(num - an) / max(1e-8, abs(num) + abs(an))))
    for ix in list(np.ndindex(x.shape))[:15]:
        old = x[ix]; x[ix] = old + eps; lp, _ = m.loss_and_dout(m.forward(x, False)[0], y)
        x[ix] = old - eps; lm, _ = m.loss_and_dout(m.forward(x, False)[0], y); x[ix] = old
        num = (lp - lm) / (2 * eps); an = dx[ix]
        worst = max(worst, min(abs(num - an), abs(num - an) / max(1e-8, abs(num) + abs(an))))
    return worst

if __name__ == "__main__":
    ok = True
    for cell in ("rnn", "lstm", "gru"):
        for task in ("classification", "regression"):
            w = check(cell, task); status = "PASS" if w < 1e-5 else "FAIL"; ok &= (w < 1e-5)
            print(f"{cell:5s} {task:15s} max error (min of abs/rel) = {w:.2e}  {status}")
    sys.exit(0 if ok else 1)
