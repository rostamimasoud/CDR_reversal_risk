"""105 - data preparation for the Sec. 4.2 stage-one Cox model (three Pacific states pilot). R side is 105_cox_fit.R; summary and pilot recomputation are 105_cox_pilot.py.

Two-part model (frequency x severity), fitted per mechanism (fire, other natural disturbance):
  frequency: cloglog(P(N_it = 1)) = beta0 + beta1 FWI_it + beta2 SM_it + y_t + u_i; N_it = 1{the mechanism's loss that year > 0.01% of the canopy}; cloglog is the grouped-time (year) proportional-hazard model, the year effect y_t is the yearly baseline hazard (discrete Breslow form), u_i is the SPDE Matern spatial random effect (Gaussian-process prior), FWI and SM are within-cell standardised current-year anomalies (as in script 91).
  severity: for cell-years with an event, log E[loss fraction] = gamma0 + w_i (gamma likelihood, w_i the same SPDE field).
  expected annual loss (the pilot's r) = P(N = 1 | covariates 0, baseline = year mean) x E[severity].
Also prepares the "any-mechanism loss >= 1%" event for the out-of-sample test (same definition as 101).
Output: out/wu/cox_pacific.csv (cell x year)"""
import numpy as np
import pandas as pd

THR_N = 1e-4


def main():
    d = pd.read_csv("out/wu/inla_pacific.csv")
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - cl.lat.values) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((cl.lon.values - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    F = np.nan_to_num(z["fire"][:, i, j])
    O = np.nan_to_num(z["other"][:, i, j])
    yi = d.year.values - z["years"][0]
    ci = d.cell.values - 1
    lf, lo = F[yi, ci], O[yi, ci]
    d["ev_fire"] = (lf > THR_N).astype(int)
    d["ev_other"] = (lo > THR_N).astype(int)
    d["sev_fire"] = np.where(lf > THR_N, lf, np.nan)
    d["sev_other"] = np.where(lo > THR_N, lo, np.nan)
    d["ev_any1"] = ((lf + lo) >= 0.01).astype(int)
    # spatial covariates (cell level, cross-cell standardised): the 2001-2015 climatologies of the FWI 95th percentile and summer root-zone soil water (no leakage into the test period);
    # the expected WHP 2023 class (1 = very low ... 5 = very high, combustible part only). WHP uses pre-2020 fire records and leaks in the out-of-sample test
    import importlib.util as ilu
    s = ilu.spec_from_file_location("m91", "91_inla_prepare.py")
    m91 = ilu.module_from_spec(s)
    s.loader.exec_module(m91)
    f = np.load("out/wu/fwi_annual_025.npz")
    fy = f["years"]
    fi = np.clip(np.rint((89.875 - cl.lat.values) / 0.25).astype(int), 0, 719)
    fj = np.clip(np.rint((cl.lon.values + 179.875) / 0.25).astype(int), 0, 1439)
    fwic = np.nanmean(f["p95"][(fy >= 2001) & (fy <= 2015)][:, fi, fj].astype("float64"), 0)
    smc = np.nanmean(m91.era5_summer_sm(cl.lat.values, cl.lon.values)[:15], 0)
    w = np.load("out/wu/pacific_whp_fractions.npy")
    whp = (w[:, :5] * np.arange(1, 6)).sum(1) / np.maximum(w[:, :5].sum(1), 1e-9)
    zs = lambda a: (a - np.nanmean(a)) / np.nanstd(a)
    cov = pd.DataFrame(dict(cell=cl.cell.values, fwic=np.nan_to_num(zs(fwic)), smc=np.nan_to_num(zs(smc)), whp=zs(whp)))
    d = d.merge(cov, on="cell", how="left")
    print("空间协变量相关：", cov[["fwic", "smc", "whp"]].corr().round(2).to_dict())
    d.to_csv("out/wu/cox_pacific.csv", index=False)
    for k, x in (("fire", lf), ("other", lo)):
        print(f"{k}: 事件格点年 {np.mean(x > THR_N):.3f}，阈值以下的损失占总损失 {x[x <= THR_N].sum() / max(x.sum(), 1e-12):.4f}，"
              f"严重度中位 {np.median(x[x > THR_N]):.4f}")
    print("任一 ≥ 1%：", d.ev_any1.mean().round(4), "（应与 inla_pacific.csv 的 event 一致：", d.event.mean().round(4), "）")


if __name__ == "__main__":
    main()
