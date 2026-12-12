"""Download GPM IMERG half-hourly precipitation (V07) for the Mathare / upper Nairobi River area and aggregate to hourly area-mean.
REQUIRES a free NASA Earthdata account (https://urs.earthdata.nasa.gov) and `pip install earthaccess xarray h5netcdf`.
NOT RUN in the authoring environment (no Earthdata credentials / network access): test on a one-week range first.
Check the variable name in the file you receive ('precipitation' in V07; 'precipitationCal' in V06)."""
import argparse, glob, os, earthaccess, numpy as np, pandas as pd, xarray as xr
BBOX = (36.70, -1.40, 37.00, -1.10)      # (west, south, east, north): ~3x3 IMERG 0.1-degree cells around Mathare / upper Nairobi River basin
ap = argparse.ArgumentParser(); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
ap.add_argument("--run", default="GPM_3IMERGHH", help="GPM_3IMERGHH (Final) | GPM_3IMERGHHL (Late) | GPM_3IMERGHHE (Early)")
ap.add_argument("--out", default="data/mathare_hourly_rain.csv"); a = ap.parse_args()
earthaccess.login()
res = earthaccess.search_data(short_name=a.run, version="07", temporal=(a.start, a.end), bounding_box=BBOX)
print(len(res), "granules"); files = earthaccess.download(res, "data/raw_imerg")
rows = []
for f in sorted(files):
    ds = xr.open_dataset(f, group="Grid" if f.endswith(".HDF5") else None, engine="h5netcdf")
    v = ds["precipitation"].sel(lon=slice(BBOX[0], BBOX[2]), lat=slice(BBOX[1], BBOX[3]))
    rows.append((pd.Timestamp(ds["time"].values[0]) if "time" in ds else None, float(v.mean(skipna=True))))
s = pd.Series(dict(rows)).sort_index()                       # mm/h rate per half hour
hourly = s.resample("1h").mean().rename("rain_mm")           # mean rate (mm/h) over the hour == hourly accumulation in mm
hourly.index.name = "time"; os.makedirs(os.path.dirname(a.out), exist_ok=True); hourly.to_csv(a.out); print("wrote", a.out, len(hourly))
