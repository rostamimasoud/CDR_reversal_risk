#!/usr/bin/env bash
# Shaded relief for the pilot maps: NOAA ETOPO 2022 15 arc-second relief model, every second point (30 arc-seconds),
# 31.5-49.6 N and 126-115.5 W, from the NOAA CoastWatch ERDDAP server, saved as ../dem/etopo2022_30s_uswest.nc.
# Downloaded in two latitude bands, because a single large request may come back with missing rows; the bands are
# joined and checked for rows of zeros. Doi of the model: 10.25921/fd45-gt74.
set -e
mkdir -p ../dem
cd ../dem
URL="https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc"
curl -s -L -o etopo_s.nc "$URL?z%5B(31.5):2:(45.998)%5D%5B(-126.0):2:(-115.5)%5D"
curl -s -L -o etopo_n.nc "$URL?z%5B(46.0):2:(49.6)%5D%5B(-126.0):2:(-115.5)%5D"
python - <<'EOF'
import numpy as np
import xarray as xr
a, b = xr.open_dataset("etopo_s.nc").load(), xr.open_dataset("etopo_n.nc").load()
m = xr.concat([a, b], dim="latitude").sortby("latitude")
z = m["z"].values
assert not (z == 0).all(axis=1).any(), "rows of zeros: download incomplete, run again"
m.to_netcdf("etopo2022_30s_uswest.nc")
print("etopo2022_30s_uswest.nc", z.shape, float(np.nanmin(z)), float(np.nanmax(z)))
EOF
rm -f etopo_s.nc etopo_n.nc
