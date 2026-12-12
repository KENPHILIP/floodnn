"""Non-neural baselines: persistence and ARIMA."""
import numpy as np, pandas as pd

def persistence_accumulation(rain, H, idx):
    """Persistence: the next H-hour accumulation equals the last H-hour accumulation."""
    past = pd.Series(rain).rolling(H, min_periods=H).sum().values
    return past[idx]

def arima_accumulation(rain, H, train_idx, test_idx, order=(2, 0, 1), stride=6):
    """ARIMA on log1p hourly rain, fitted on the TRAINING period only; rolling multi-step forecasts for test origins.
    Returns forecast H-hour accumulations at origins test_idx[::stride] (others NaN)."""
    from statsmodels.tsa.arima.model import ARIMA
    z = np.log1p(np.asarray(rain, float))
    res = ARIMA(z[train_idx], order=order).fit()
    out = np.full(len(test_idx), np.nan)
    cur = res.append(z[train_idx[-1] + 1:test_idx[0] + 1], refit=False) if test_idx[0] > train_idx[-1] else res
    last = test_idx[0]
    for k, t in enumerate(test_idx):
        if k % stride == 0:
            if t > last: cur = cur.append(z[last + 1:t + 1], refit=False); last = t
            f = cur.forecast(H)
            out[k] = np.expm1(np.clip(f, 0, None)).sum()
    return out
