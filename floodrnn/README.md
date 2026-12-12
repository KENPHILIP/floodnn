# floodrnn — LSTM/GRU short-term flood-risk forecasting, Mathare (CCD 7154)

Student: Odhiambo Kenphillip (CT404/206051/25) · Course: CCD 7154 Neural Networks · Lecturer: Dr. Amos Chege Kirongo

## What is in this repository, and what has / has not been run

| Component | File | Status in the authoring environment |
|---|---|---|
| Vanilla RNN, LSTM, GRU from first principles (forward + hand-derived BPTT), Adam, global-norm gradient clipping | `src/floodrnn/cells.py` | Written and **verified** |
| Numerical gradient check of the BPTT (6 configurations) | `tests/test_gradients.py` | **Run: all PASS** (max error ~1e-10) |
| Features, proxy-label calibration (train period only), windowing, chronological split, train-only scaling | `src/floodrnn/data.py` | Run on synthetic data only |
| Training loop, early stopping, per-step gradient diagnostic (vanishing gradients) | `src/floodrnn/train.py` | Run on synthetic data only |
| Baselines: persistence, ARIMA | `src/floodrnn/baselines.py` | Persistence run on synthetic data; ARIMA **not yet run** |
| Metrics (RMSE, MAE, precision, recall, F1, CSI, PR-AUC, ROC-AUC, Brier) | `src/floodrnn/metrics.py` | Run on synthetic data only |
| Explainability: gradient×input saliency, permutation importance | `src/floodrnn/explain.py` | Run on synthetic data only |
| IMERG and CHIRPS download scripts | `scripts/get_imerg.py`, `scripts/get_chirps.py` | **Not run** (need Earthdata login / internet) |
| PyTorch implementation of the same cells + parity test vs `torch.nn.LSTM` | `torch_impl/` | **Not run** (PyTorch could not be installed there). Run `python torch_impl/test_cells_torch.py` first |
| Synthetic smoke test | `scripts/run_synthetic_demo.py` | Run. **Its numbers are not results** |

**There are no real-data results in this repository yet.** Everything printed by `run_synthetic_demo.py` comes from a made-up rainfall series
and exists only to show that the pipeline executes. Do not quote it anywhere.

## Run order
1. `pip install -r requirements.txt`
2. `python tests/test_gradients.py` — must print PASS six times.
3. Get data: `python scripts/get_imerg.py --start 2015-01-01 --end 2015-01-08` (one-week test first), then the full range; optionally `scripts/get_chirps.py`.
   Result: `data/mathare_hourly_rain.csv` with columns `time,rain_mm`.
4. Train/evaluate (PyTorch): `python torch_impl/train_torch.py --csv data/mathare_hourly_rain.csv --cell lstm --H 6 --L 48 --hidden 32`
   (repeat for `rnn`, `gru`, and for H in 1, 3, 6, 12, 24 for the lead-time analysis; several seeds each).
   The NumPy reference in `src/floodrnn/` can be used instead via `scripts/run_synthetic_demo.py` as a template.
5. Baselines, explainability and figures: use `baselines.py`, `explain.py` and `metrics.py` on the same windows/splits.

## Design rules that must not be broken
* Split chronologically (train → validation → test). Never shuffle across time. Windows may be shuffled **inside the training period** only.
* Fit scalers and calibrate the proxy-label threshold on the **training period only**.
* Choose the decision threshold on the **validation** period; report test metrics once.
* Report PR-AUC, F1, CSI (not accuracy) — flood-risk events are rare.
* Report the share of missing rainfall values that were filled, and several random seeds.

## Reproducibility
Fixed seeds are set in the scripts; record package versions with `pip freeze > results/environment.txt`.

## AI-use disclosure
Code scaffolding and documentation in this repository were drafted with the help of an AI assistant (Claude, Anthropic) and then
checked by running the gradient test and the smoke test. The author must review, run and take responsibility for all code, and state this
in the "AI Use Statement" required by the lecturer.
