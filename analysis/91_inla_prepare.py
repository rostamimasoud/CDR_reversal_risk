"""91 - data preparation for the Sec. 4.2 formal estimation (INLA jointly estimating the margins and the latent field). The R side is 91_inla_fit.R.

The plan: the marginal hazard uses a Cox model with a spatial random effect and climate covariates; the Matern parameters of the latent field are estimated together with the margins in one INLA fit, read from the hyperparameter posterior; the pairwise composite likelihood (our tetrachoric inversion, script 67) is the check.

This implementation (three Pacific US states, 1/6 deg, 2001-2022): event E_it = 1{annual natural disturbance >= 1% of canopy} (as 67's main); model probit(P(E_it = 1)) = beta0 + beta1 FWI_it + beta2 SM_it + y_t + u_i + v_it, with y_t the year iid (common year effect, the yearly baseline hazard of a Cox), u_i the SPDE Matern spatial field (persistent spatial hazard differences, the marginal hazard's spatial random effect), v_it the yearly independent-replicate SPDE Matern field (the annual latent field: within-year spatial correlation), probit rather than cloglog so the latent variable is linear predictor + N(0,1) and directly comparable with the tetrachoric correlation under a Gaussian copula; covariates FWI_it the current-year daily-FWI 95th percentile (73) standardised within cell, SM_it the current-year Jun-Sep ERA5 root-zone soil-water anomaly standardised within cell (negative = dry).
Output: out/wu/inla_pacific.csv (one row per cell x year), out/wu/inla_pacific_cells.csv (cell coordinates, km, Albers equal-area)"""
import glob
import importlib.util as ilu
import numpy as np
import pandas as pd
import eccodes
from rasterio.warp import transform


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m88 = _load("m88", "88_real_portfolio_west.py")
THR = 0.01


def era5_summer_sm(lat, lon):
    """The Jun-Sep root-zone (0-100 cm, depth-weighted) soil-water mean of each year 2001-2022, the nearest 0.25-degree cell."""
    il = np.rint((90.0 - lat) / 0.25).astype(int)
    io = np.rint((lon % 360) / 0.25).astype(int) % 1440
    wt = {"swvl1": 0.07, "swvl2": 0.21, "swvl3": 0.72}
    acc = np.zeros((22, len(lat)))
    n = np.zeros(22)
    for f in sorted(glob.glob("../raw/ERA5_SM/swvl_*.grib")):
        with open(f, "rb") as fh:
            while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
                dd = eccodes.codes_get(h, "dataDate")
                y, mo = dd // 10000, dd // 100 % 100
                if 2001 <= y <= 2022 and 6 <= mo <= 9:
                    sn = eccodes.codes_get(h, "shortName")
                    v = eccodes.codes_get_values(h).reshape(721, 1440)
                    acc[y - 2001] += wt[sn] * v[il, io]
                    if sn == "swvl1":
                        n[y - 2001] += 1
                eccodes.codes_release(h)
    return acc / n[:, None]


def main():
    c = m88.cells()
    m59 = m88.m59
    rate, lat, lon, *_ = m59.load(2)
    i = np.array([np.argmin(abs(lat - a)) for a in c["lat"]])
    j = np.array([np.argmin(abs(lon - b)) for b in c["lon"]])
    r = rate[:, i, j]
    E = (np.nan_to_num(r) > THR).astype(int)                          # (22, M)
    f = np.load("out/wu/fwi_annual_025.npz")
    fy = f["years"]
    fi = np.clip(np.rint((89.875 - c["lat"]) / 0.25).astype(int), 0, 719)
    fj = np.clip(np.rint((c["lon"] + 179.875) / 0.25).astype(int), 0, 1439)
    fwi = f["p95"][(fy >= 2001) & (fy <= 2022)][:, fi, fj].astype("float64")
    sm = era5_summer_sm(c["lat"], c["lon"])
    z = lambda a: (a - np.nanmean(a, 0)) / np.where(np.nanstd(a, 0) > 0, np.nanstd(a, 0), 1)
    fwi_z, sm_z = np.nan_to_num(z(fwi)), np.nan_to_num(z(sm))
    x, y = transform("EPSG:4326", "EPSG:5070", c["lon"].tolist(), c["lat"].tolist())
    cells = pd.DataFrame(dict(cell=np.arange(c["M"]) + 1, x_km=np.array(x) / 1000, y_km=np.array(y) / 1000,
                              lat=c["lat"], lon=c["lon"], state=np.array(m88.STATES)[c["state"]]))
    cells.to_csv("out/wu/inla_pacific_cells.csv", index=False)
    T, M = E.shape
    df = pd.DataFrame(dict(cell=np.tile(np.arange(M) + 1, T), year=np.repeat(np.arange(2001, 2023), M),
                           event=E.ravel(), fwi=fwi_z.ravel(), sm=sm_z.ravel()))
    df.to_csv("out/wu/inla_pacific.csv", index=False)
    print(f"写出 {len(df)} 行（{M} 格点 × {T} 年）；事件比例 {E.mean():.3f}；"
          f"事件与 FWI 的相关 {np.corrcoef(E.ravel(), fwi_z.ravel())[0, 1]:+.3f}，与 SM {np.corrcoef(E.ravel(), sm_z.ravel())[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
