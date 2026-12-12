"""Data preparation: features, labels, windowing, time-respecting split, scaling (no shuffling across time)."""
import numpy as np, pandas as pd

def load_series(path):
    """CSV with columns: time (UTC, hourly), rain_mm (area-mean over the Mathare/Nairobi River catchment)."""
    df = pd.read_csv(path, parse_dates=["time"]).sort_values("time").set_index("time")
    df = df.asfreq("1h")
    if df["rain_mm"].isna().any():
        df["rain_mm"] = df["rain_mm"].fillna(0.0)        # documented limitation: gaps treated as dry; report the share filled
    return df

def build_features(df):
    r = df["rain_mm"]
    f = pd.DataFrame(index=df.index)
    f["rain"] = r
    f["log_rain"] = np.log1p(r)
    for k in (3, 6, 24, 72):                           # antecedent accumulations (past only, no look-ahead)
        f[f"acc_{k}h"] = r.rolling(k, min_periods=1).sum()
    h = df.index.hour.values; d = df.index.dayofyear.values
    f["sin_hour"], f["cos_hour"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["sin_doy"], f["cos_doy"] = np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)
    return f

def future_accumulation(rain, H):
    """sum of rain over (t, t+H]; NaN at the tail where the horizon is incomplete."""
    r = pd.Series(rain)
    fut = r[::-1].rolling(H, min_periods=H).sum()[::-1].shift(-1)
    return fut.values

def calibrate_threshold(train_rain, H, event_windows=None, q=0.99):
    """Flood-risk proxy threshold, calibrated on the TRAINING period only.
    If documented flood windows (start, end) are supplied: theta = smallest peak H-hour accumulation among them.
    Otherwise: the q-quantile of training H-hour accumulations (documented as a proxy label / limitation)."""
    acc = pd.Series(train_rain).rolling(H, min_periods=H).sum()
    if event_windows:
        peaks = [acc.loc[s:e].max() for s, e in event_windows if acc.loc[s:e].notna().any()]
        if peaks: return float(min(peaks))
    return float(np.nanquantile(acc.values, q))

def make_windows(X, y, L, idx):
    """X: (N, D) scaled features, y: (N,), idx: end-of-window time indices. Returns (n, L, D), (n,)."""
    idx = np.asarray([i for i in idx if i >= L - 1])
    Xw = np.stack([X[i - L + 1:i + 1] for i in idx]); return Xw, y[idx], idx

def time_split(index, train_end, val_end):
    """Chronological split. train: <= train_end ; val: (train_end, val_end] ; test: > val_end."""
    tr = np.where(index <= pd.Timestamp(train_end))[0]
    va = np.where((index > pd.Timestamp(train_end)) & (index <= pd.Timestamp(val_end)))[0]
    te = np.where(index > pd.Timestamp(val_end))[0]
    return tr, va, te

class Scaler:
    def fit(self, X): self.mu, self.sd = X.mean(0), X.std(0) + 1e-8; return self
    def transform(self, X): return (X - self.mu) / self.sd
