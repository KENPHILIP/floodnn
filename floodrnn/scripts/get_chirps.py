"""Download CHIRPS-2.0 daily (Africa, 0.05 degree) and compute the area mean over the Mathare / upper Nairobi River box.
Open access, no login. Daily resolution only: use for cross-checking IMERG and for the long-record daily experiments.
NOT RUN in the authoring environment (no external network): test on a one-week range first. Needs: pip install rasterio requests."""
import argparse, gzip, io, os, requests, numpy as np, pandas as pd, rasterio
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds
BBOX = (36.70, -1.40, 37.00, -1.10)
URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_daily/tifs/p05/{y}/chirps-v2.0.{y}.{m:02d}.{d:02d}.tif.gz"
ap = argparse.ArgumentParser(); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True); ap.add_argument("--out", default="data/mathare_daily_chirps.csv"); a = ap.parse_args()
rows = []
for day in pd.date_range(a.start, a.end):
    r = requests.get(URL.format(y=day.year, m=day.month, d=day.day), timeout=60)
    if r.status_code != 200: print("missing", day.date(), r.status_code); rows.append((day, np.nan)); continue
    with MemoryFile(gzip.decompress(r.content)) as mf, mf.open() as ds:
        arr = ds.read(1, window=from_bounds(*BBOX, ds.transform)).astype(float); arr[arr < 0] = np.nan; rows.append((day, np.nanmean(arr)))
df = pd.DataFrame(rows, columns=["time", "rain_mm"]); os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False); print("wrote", a.out, len(df))
