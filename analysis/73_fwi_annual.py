"""73 - the daily CEMS fire weather index (ERA5-driven, GEFF v4.1) to yearly indicators, placed on the GFED5 0.25-degree grid.

Input: ../raw/CEMS_FWI/fwi_<year>.grib, 1997-2022, daily, 0.25-degree regular grid; latitude 90 to -90 (721 rows, cells on multiples of 0.25), longitude 0 to 359.75; land only.
Indicators per cell per year: the daily FWI mean, the 95th percentile (fire-season extreme), the count of days with FWI > 30; calendar year (the southern-hemisphere fire season straddles years, e.g. Australia Dec-Feb, not split here).
Grid: the GFED5 / LUH2 0.25-degree cell centres (latitude 89.875 to -89.875, longitude -179.875 to 179.875) sit exactly midway between four FWI cells, so the four-point mean is taken (missing excluded).
Output: out/wu/fwi_annual_025.npz (years, mean, p95, ndays30, shape (year, 720, 1440), float32)."""
import os
import numpy as np
import eccodes

SRC = "../raw/CEMS_FWI"
OUT = "out/wu/fwi_annual_025.npz"
Y0, Y1 = 1997, 2022
NI, NJ = 1440, 721


def read_year(y):
    """Return (day, land-point) float32 and the flat index of the land points."""
    vals, idx = [], None
    with open(f"{SRC}/fwi_{y}.grib", "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            assert eccodes.codes_get(h, "Ni") == NI and eccodes.codes_get(h, "Nj") == NJ
            miss = eccodes.codes_get(h, "missingValue")
            v = eccodes.codes_get_values(h)
            eccodes.codes_release(h)
            if idx is None:
                idx = np.flatnonzero(v != miss)
            vals.append(v[idx].astype("float32"))
    return np.stack(vals), idx


def to025(a_flat, idx):
    """Yearly indicators on the FWI grid (land points) to the 0.25-degree centres, four-point mean."""
    F = np.full(NI * NJ, np.nan, "float32")
    F[idx] = a_flat
    F = F.reshape(NJ, NI)
    k = (720 + np.arange(1440)) % NI                     # the FWI column west of GFED column c
    k1 = (k + 1) % NI
    st = np.stack([F[:-1][:, k], F[1:][:, k], F[:-1][:, k1], F[1:][:, k1]])
    with np.errstate(all="ignore"):
        return np.nanmean(st, axis=0)


def main():
    years = np.arange(Y0, Y1 + 1)
    out = {k: np.full((len(years), 720, 1440), np.nan, "float32") for k in ("mean", "p95", "ndays30")}
    for t, y in enumerate(years):
        v, idx = read_year(y)
        out["mean"][t] = to025(v.mean(0), idx)
        out["p95"][t] = to025(np.percentile(v, 95, axis=0), idx)
        out["ndays30"][t] = to025((v > 30).sum(0).astype("float32"), idx)
        print(f"{y}: {v.shape[0]} 天，陆地点 {v.shape[1]}，全球陆地均值 {np.nanmean(out['mean'][t]):.2f}，"
              f"p95 均值 {np.nanmean(out['p95'][t]):.2f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, years=years, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
