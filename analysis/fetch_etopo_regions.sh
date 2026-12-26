#!/usr/bin/env bash
# Shaded relief for the Australian and Mediterranean maps: NOAA ETOPO 2022 15 arc-second
# relief model, every 8th point (2 arc-minutes), from the NOAA CoastWatch ERDDAP server, in two latitude bands per
# region (a single large request may come back incomplete), joined and interpolated onto a regular latitude axis.
# Output: ../dem/etopo2022_2min_australia.nc (50-4 S, 104-160 E), ../dem/etopo2022_2min_med.nc (30-56 N, 14 W-35 E).
# Doi of the model: 10.25921/fd45-gt74.
set -e
mkdir -p ../dem
cd ../dem
URL="https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc"
get() {   # name lat0 latmid lat1 lon0 lon1
  curl -s -L -o "$1_a.nc" "$URL?z%5B($2):8:($3)%5D%5B($5):8:($6)%5D"
  curl -s -L -o "$1_b.nc" "$URL?z%5B($3):8:($4)%5D%5B($5):8:($6)%5D"
  python - "$1" <<'EOF'
import sys
import numpy as np
import xarray as xr
n = sys.argv[1]
parts = [xr.open_dataset(f"{n}_{s}.nc").load() for s in "ab"]
for p in parts:
    assert not (p["z"].values == 0).all(axis=1).any(), "rows of zeros: download incomplete, run again"
m = xr.concat(parts, dim="latitude").sortby("latitude").drop_duplicates("latitude")
lat = m["latitude"].values
step = np.median(np.diff(lat))
r = m.interp(latitude=np.arange(lat[0], lat[-1] + step / 2, step))
r.to_netcdf(f"etopo2022_2min_{n}.nc")
print(f"etopo2022_2min_{n}.nc", r["z"].shape, float(r["z"].min()), float(r["z"].max()))
EOF
  rm -f "$1_a.nc" "$1_b.nc"
}
get australia -50.0 -27.0 -4.0 104.0 160.0
get med 30.0 43.0 56.0 -14.0 35.0
