"""SYNTHETIC SMOKE TEST ONLY. Generates a fake rainfall series to prove the pipeline runs end to end.
The numbers it prints are NOT results and must never be reported in the proposal, evaluation report or manuscript."""
import sys, numpy as np, pandas as pd, json
sys.path.insert(0, "src")
from floodrnn.data import *; from floodrnn.cells import SeqModel; from floodrnn.train import train, gradient_by_timestep
from floodrnn.metrics import *; from floodrnn.baselines import persistence_accumulation
from floodrnn.explain import saliency, permutation_importance

rng = np.random.default_rng(42)
idx = pd.date_range("2005-01-01", "2014-12-31 23:00", freq="1h")
n = len(idx); doy = idx.dayofyear.values; hr = idx.hour.values
season = 0.5 + 0.5 * (np.cos(2 * np.pi * (doy - 100) / 182.6) > 0.2)           # two wet seasons (toy)
wet = np.zeros(n, bool); p_ww, p_dw = 0.85, 0.01 * season * (1 + (hr >= 14) * (hr <= 19))
for t in range(1, n): wet[t] = rng.random() < (p_ww if wet[t - 1] else p_dw[t])
rain = np.where(wet, rng.gamma(0.8, 3.0, n), 0.0)
df = pd.DataFrame({"rain_mm": rain}, index=idx)
H, L = 6, 48
F = build_features(df); X = F.values; names = list(F.columns)
tr, va, te = time_split(df.index, "2011-12-31 23:00", "2012-12-31 23:00")
theta = calibrate_threshold(df["rain_mm"].values[tr], H, q=0.99)
acc = future_accumulation(df["rain_mm"].values, H); y = (acc >= theta).astype(float)
ok = ~np.isnan(acc)
sc = Scaler().fit(X[tr]); Xs = sc.transform(X)
W = {}
for nm, ix in (("train", tr), ("val", va), ("test", te)):
    ix = np.array([i for i in ix if ok[i]])
    # subsample negatives in training only, to keep the numpy demo fast (documented)
    if nm == "train":
        pos = ix[y[ix] == 1]; neg = ix[y[ix] == 0]; ix = np.sort(np.concatenate([pos, rng.choice(neg, min(len(neg), 12 * len(pos)), replace=False)]))
    W[nm] = make_windows(Xs, y, L, ix)
print("SYNTHETIC SMOKE TEST – numbers below are NOT results")
print("windows:", {k: (v[0].shape, int(v[1].sum())) for k, v in W.items()}, "theta(mm/6h)=%.2f" % theta)
rep = {}
for cell in ("rnn", "lstm", "gru"):
    print(f"\n[{cell}]"); m = SeqModel(cell, len(names), 16, "classification", seed=1)
    train(m, W["train"][0], W["train"][1], W["val"][0], W["val"][1], epochs=6, batch=128, lr=3e-3, clip=1.0, patience=3, verbose=True)
    pv, pt = m.predict(W["val"][0]), m.predict(W["test"][0]); thr = best_f1_threshold(W["val"][1], pv)
    rep[cell] = classification_report(W["test"][1], pt, thr)
    gh = gradient_by_timestep(m, W["train"][0][:128], W["train"][1][:128]); rep[cell]["grad_ratio_first_over_last_step"] = float(gh[0] / (gh[-1] + 1e-12))
pers = persistence_accumulation(df["rain_mm"].values, H, W["test"][2]) >= theta
rep["persistence"] = classification_report(W["test"][1], pers.astype(float), 0.5)
for k, v in rep.items(): print(k, {a: float(f'{b:.3g}') if isinstance(b, float) else b for a, b in v.items()})
sal = saliency(m, W["test"][0][:500]); print("saliency shape (T,D):", sal.shape)
base, imp = permutation_importance(m, W["test"][0][:1500], W["test"][1][:1500], names, n_repeats=2); print("perm. importance computed for", len(imp), "features")
json.dump(rep, open("results/synthetic_smoke_test.json", "w"), indent=1)
