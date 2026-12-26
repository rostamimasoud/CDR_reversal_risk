#!/usr/bin/env bash
# Shaded relief for the world maps: NOAA ETOPO 2022 15 arc-second relief model, every 24th point (6 arc-minutes),
# 60 S - 80 N, from the NOAA CoastWatch ERDDAP server, saved as ../dem/etopo2022_6min_global.nc. Downloaded in five
# latitude bands, because a single large request may come back incomplete; the bands are joined and interpolated
# linearly in latitude onto a regular 0.1-degree axis, which fills the row lost at each band join.
# Doi of the model: 10.25921/fd45-gt74.
set -e
mkdir -p ../dem
cd ../dem
URL="https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc"
for b in "-60.0:-30.1" "-30.0:0.0" "0.1:30.0" "30.1:60.0" "60.1:80.0"; do
  curl -s -L -o "band_${b%%:*}.nc" "$URL?z%5B(${b%%:*}):24:(${b##*:})%5D%5B(-180.0):24:(180.0)%5D"
done
python - <<'EOF'
import glob
import numpy as np
import xarray as xr
parts = [xr.open_dataset(f).load() for f in sorted(glob.glob("band_*.nc"))]
for p in parts:
    assert not (p["z"].values == 0).all(axis=1).any(), "rows of zeros: download incomplete, run again"
m = xr.concat(parts, dim="latitude").sortby("latitude")
r = m.interp(latitude=np.round(np.arange(-59.99791666666667, 80.0021, 0.1), 8))
r.to_netcdf("etopo2022_6min_global.nc")
print("etopo2022_6min_global.nc", r["z"].shape)
EOF
rm -f band_*.nc
