"""119a - aggregate the Hasler et al. 2024 albedo and net climate effect (0.005 deg) to the global 1/6-degree grid (aligned with 116's cells: edges 90N - k/6, -180 + k/6).

Data (../albedo_hasler, Harvard Dataverse doi:10.7910/DVN/G17RXL, 2026-03-16 version):
  AlbedoRadiativeForcing[_MinimumValue|_MaximumValue].tif: the albedo change from restoring tree cover in Mg CO2e/ha (negative = warming); median / min / max are statistics over six radiative kernels.
  NetClimateImpact.tif: Walker et al. 2022 potential carbon stock + albedo, Mg CO2e/ha.
  Domain 90N-60S; pixels averaged into the 1/6-degree cell containing their centre (finite values only, |value| < 1e4).
Output: out/wu/albedo_hasler_16.npz (A_med, A_min, A_max, NCI cell means and pixel counts, shape (900, 2160), row 0 = 90N)"""
import os
import time
import numpy as np
import rasterio

D = "../albedo_hasler"
FILES = dict(A_med="AlbedoRadiativeForcing.tif", A_min="AlbedoRadiativeForcing_MinimumValue.tif",
             A_max="AlbedoRadiativeForcing_MaximumValue.tif", NCI="NetClimateImpact.tif")
NY, NX = 900, 2160
OUT = "out/wu/albedo_hasler_16.npz"


def aggregate(path):
    s = np.zeros(NY * NX)
    n = np.zeros(NY * NX)
    with rasterio.open(path) as r:
        T = r.transform
        for _, w in r.block_windows(1):
            a = r.read(1, window=w).astype("float64")
            rows = w.row_off + np.arange(w.height)
            cols = w.col_off + np.arange(w.width)
            lat = T.f + (rows + 0.5) * T.e
            lon = T.c + (cols + 0.5) * T.a
            ii = np.clip(np.floor((90.0 - lat) * 6).astype(int), 0, NY - 1)
            jj = np.clip(np.floor((lon + 180.0) * 6).astype(int), 0, NX - 1)
            idx = (ii[:, None] * NX + jj[None, :]).ravel()
            v = a.ravel()
            ok = np.isfinite(v) & (np.abs(v) < 1e4)
            s += np.bincount(idx[ok], weights=v[ok], minlength=NY * NX)
            n += np.bincount(idx[ok], minlength=NY * NX)
    with np.errstate(invalid="ignore"):
        return (s / n).reshape(NY, NX), n.reshape(NY, NX)


def main():
    out = {}
    for k, f in FILES.items():
        p = os.path.join(D, f)
        if not os.path.exists(p):
            print("缺文件", p)
            continue
        t = time.time()
        out[k], out[f"n_{k}"] = aggregate(p)
        v = out[k][np.isfinite(out[k])]
        print(f"{k}: {time.time() - t:.0f} s，有效格点 {v.size}，分位 5/50/95 = {np.percentile(v, [5, 50, 95]).round(1)}", flush=True)
    np.savez_compressed(OUT, lat_edge_top=90.0, step=1 / 6, **out)


if __name__ == "__main__":
    main()
