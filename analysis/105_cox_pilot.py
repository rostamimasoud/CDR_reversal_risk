"""105 - results, out-of-sample test and pilot recomputation of the Cox model (two parts: discrete-time proportional-hazard frequency x gamma severity). The fit is in 105_cox_fit.R.

Covariate sets: none (only the within-cell anomalies of FWI, SM plus the spatial field); clim (add the 2001-2015 climatologies of the FWI 95th percentile and summer root-zone soil water, main); climwhp (add WHP 2023; WHP uses pre-2020 fire records and leaks in the out-of-sample test, reference only).
1. Coefficients: hazard ratios (anomalies one within-cell standard deviation; climatologies and WHP one cross-cell standard deviation), spatial-field range and standard deviation, year-effect standard deviation.
2. Out-of-sample (2001-2015 fit, 2016-2022 test): Brier of the "any-mechanism loss >= 1%" event (covariate anomalies 0, year effects averaged over training), compared with the shrunk frequency of script 101; the cross-cell correlation and mean ratio of each mechanism's expected annual loss r = P x E[severity] against the realised annual loss.
3. Pilot recomputation: replace the shrunk frequency with the full-record Cox hazard, otherwise as in script 90 (SSP3-7.0, phi = 0 + sigma and 0.9 + sigma).
Output: out/summary_105.txt, out/wu/cox_hazard.npz"""
import importlib.util as ilu
import numpy as np
import pandas as pd


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_105.txt"
E_ = 60
COVS = {"none": [], "clim": ["fwic", "smc"], "climwhp": ["fwic", "smc", "whp"], "climlf": ["fwic", "smc", "lf"]}
cll = lambda x: 1 - np.exp(-np.exp(x))
D = pd.read_csv("out/wu/cox_pacific.csv")
X = D.groupby("cell")[["fwic", "smc", "whp", "lf"]].first().sort_index()


def fit(resp, last, covs):
    t = f"out/wu/cox_{resp}_{last}_{E_}_{covs}"
    fx = pd.read_csv(f"{t}_fixed.csv").set_index("name")
    u = pd.read_csv(f"{t}_u.csv").sort_values("cell").u.values
    yr = pd.read_csv(f"{t}_year.csv") if resp.startswith("ev_") else None
    return fx, u, yr


def linpred(fx, u, covs):
    lin = fx.loc["b0", "mean"] + u
    for v in COVS[covs]:
        lin = lin + fx.loc[v, "mean"] * X[v].values
    return lin


def freq_prob(resp, last, covs):
    fx, u, yr = fit(resp, last, covs)
    lin = linpred(fx, u, covs)
    return np.mean([cll(lin + y) for y in yr.y.values], 0)


def sev_mean(resp, last, covs):
    fx, u, _ = fit(resp, last, covs)
    return np.exp(linpred(fx, u, covs))


def rate(k, last, covs):
    return freq_prob(f"ev_{k}", last, covs) * sev_mean(f"sev_{k}", last, covs)


def main():
    __import__("os").environ["PILOT_HAZARD"] = "shrunk"           # this script uses the shrunk frequency as the reference
    years = np.sort(D.year.unique())
    ev1 = D.pivot(index="year", columns="cell", values="ev_any1").values
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    i = np.rint((z["lat"][0] - cl.lat.values) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((cl.lon.values - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    F, O = np.nan_to_num(z["fire"][:, i, j]), np.nan_to_num(z["other"][:, i, j])
    st = cl.state.map({"CA": 0, "OR": 1, "WA": 2}).values
    tr, te = years <= 2015, years > 2015
    L = ["=" * 78, "105 — 第一阶段的 Cox 模型（离散时间比例危险频率 × gamma 严重度，INLA + SPDE，网格 60 km），太平洋三州 1803 格点", "=" * 78, ""]

    L += ["一　系数（全记录 2001–2022；危险率比 [95% 区间]）"]
    for covs in ("clim", "climwhp"):
        L.append(f"  协变量 {covs}")
        for resp, nm in (("ev_fire", "火：频率"), ("ev_other", "其他：频率"), ("sev_fire", "火：严重度"), ("sev_other", "其他：严重度")):
            fx, u, yr = fit(resp, 2022, covs)
            hr = lambda k: f"{np.exp(fx.loc[k, 'mean']):.2f} [{np.exp(fx.loc[k, 'q025']):.2f}, {np.exp(fx.loc[k, 'q975']):.2f}]"
            names = COVS[covs] + (["fwi", "sm"] if resp.startswith("ev_") else [])
            lab = {"fwic": "FWI 气候态", "smc": "土壤水气候态", "whp": "WHP", "fwi": "FWI 距平", "sm": "SM 距平"}
            extra = f"；年份效应标准差 {fx.loc['Precision for year', 'mean'] ** -0.5:.2f}" if resp.startswith("ev_") else ""
            L.append(f"    {nm:10s} " + "，".join(f"{lab[k]} {hr(k)}" for k in names)
                     + f"；空间场范围 {fx.loc['Range for u', 'mean']:.0f} km、标准差 {fx.loc['Stdev for u', 'mean']:.2f}" + extra)
    L.append("")

    yt = ev1[te]
    b_clim = np.mean((ev1[tr].mean() - yt) ** 2)
    f_cell = ev1[tr].mean(0)
    sm_st = np.array([f_cell[st == k].mean() for k in range(3)])
    p_shr = (tr.sum() * f_cell + 5 * sm_st[st]) / (tr.sum() + 5)
    L += ["二　样本外：2001–2015 拟合，2016–2022 检验",
          f"  {'预测':30s} │ {'任一 ≥ 1%：Brier':>14s} {'技巧':>7s} │ {'火 r：相关':>9s} {'均值比':>6s} │ {'其他 r：相关':>10s} {'均值比':>6s}"]
    obs = {"fire": F[te].mean(0), "other": O[te].mean(0)}
    shr = {}
    for k, A in (("fire", F), ("other", O)):
        a = A[tr].mean(0)
        sm_k = np.array([a[st == s].mean() for s in range(3)])
        shr[k] = (tr.sum() * a + 5 * sm_k[st]) / (tr.sum() + 5)
    bs = np.mean((p_shr[None] - yt) ** 2)
    L.append(f"  {'收缩频率（试点现用）':30s} │ {bs:14.5f} {1 - bs / b_clim:+7.3f} │ {np.corrcoef(shr['fire'], obs['fire'])[0, 1]:9.2f} "
             f"{shr['fire'].mean() / obs['fire'].mean():6.2f} │ {np.corrcoef(shr['other'], obs['other'])[0, 1]:10.2f} {shr['other'].mean() / obs['other'].mean():6.2f}")
    for covs in ("none", "clim", "climwhp"):
        p = freq_prob("ev_any1", 2015, covs)
        bs = np.mean((p[None] - yt) ** 2)
        rf, ro = rate("fire", 2015, covs), rate("other", 2015, covs)
        L.append(f"  {'Cox，协变量 ' + covs + ('（WHP 泄漏）' if covs == 'climwhp' else ''):30s} │ {bs:14.5f} {1 - bs / b_clim:+7.3f} │ "
                 f"{np.corrcoef(rf, obs['fire'])[0, 1]:9.2f} {rf.mean() / obs['fire'].mean():6.2f} │ {np.corrcoef(ro, obs['other'])[0, 1]:10.2f} {ro.mean() / obs['other'].mean():6.2f}")
    L += ["  （检验期火损失均值是训练期的 {:.1f} 倍，其他扰动 {:.1f} 倍，所以所有预测的均值比都远离 1）".format(
        F[te].mean() / F[tr].mean(), O[te].mean() / O[tr].mean()), ""]

    m90 = _load("m90", "90_plan_portfolio_west.py")
    m88 = m90.m88
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    c = md.c
    assert np.allclose(c["lat"], cl.lat.values)
    emp = (c["r_fire"].copy(), c["r_other"].copy())
    hz = {"收缩频率": emp, "Cox none": (rate("fire", 2022, "none"), rate("other", 2022, "none")),
          "Cox clim": (rate("fire", 2022, "clim"), rate("other", 2022, "clim")),
          "Cox climwhp": (rate("fire", 2022, "climwhp"), rate("other", 2022, "climwhp"))}
    nofire = F.sum(0) == 0
    L += ["三　试点重算（SSP3-7.0，同一组情景）",
          f"  {'危险率':12s} │ {'火 均值':>8s} {'与收缩频率相关':>12s} {'无记录格点中位':>12s} │ {'其他 均值':>9s} │ {'相关':10s} │ "
          f"{'百年逆转中位':>10s} {'加州':>5s} │ {'均匀 α比.95':>10s} {'Φ*/E[L]':>8s} │ {'最优 α比.95':>10s} {'Φ*/E[L]':>8s} {'成本':>7s} {'加州份额':>7s} {'造林占冷却':>8s}"]
    fn, ff = m88.multipliers(c, "fire", "ssp370")
    on, of = m90.mult_other(c, "ssp370")
    for nm, (a, b) in hz.items():
        c["r_fire"], c["r_other"] = a, b
        md.Hf, md.pf, _ = m90.path(a, fn, ff)
        md.Ho, md.po, _ = m90.path(b, on, of)
        md.p = 1 - (1 - md.pf) * (1 - md.po)
        for cn, phi in (("φ=0 + σ", 0.0), ("φ=0.9 + σ", 0.9)):
            Cf, Co = md.corr(phi, True, tables)
            Ls = md.loss(Cf, Co)
            mu = m90.metrics(Ls, np.ones(md.M), np.zeros(md.M), md.binf, md.bs, md.p, Cf)
            r, cap = m90.optimise(md, Ls, m90.COST_IPCC, True)
            mt = m90.metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf) if r["ok"] else None
            L.append(f"  {nm:12s} │ {a.mean():8.3%} {np.corrcoef(a, emp[0])[0, 1]:12.2f} {np.median(a[nofire]):12.4%} │ {b.mean():9.4%} │ {cn:10s} │ "
                     f"{np.median(md.p):10.2f} {np.median(md.p[c['state'] == 0]):5.2f} │ {mu['r0.95']:10.2f} {mu['phi1']:8.2f} │ "
                     + (f"{mt['r0.95']:10.2f} {mt['phi1']:8.2f} {r['cost']:7.0f} {r['uf'][c['state'] == 0].sum() / r['uf'].sum():7.0%} {mt['fshare']:8.0%}" if mt else "求解失败"))
            print(L[-1], flush=True)
    np.savez("out/wu/cox_hazard.npz", **{f"{k.replace(' ', '_')}_{m}": v[q] for k, v in hz.items() for q, m in ((0, "fire"), (1, "other"))})
    L += [f"  （2001–2022 没有火灾损失记录的格点 {int(nofire.sum())} 个）", "", "读法",
          "  · 频率模型的 cloglog 是年分组的比例危险模型，年份效应即基线危险率的逐年值；距平的 HR 是年际敏感度，气候态与 WHP 的 HR 是空间差异",
          "  · 期望年损失率 = 事件概率（距平 0、基线取年份平均）× gamma 严重度均值；与试点的收缩频率同口径（年损失占树冠比例）",
          "  · 网格边长 30 与 60 km 在检验期 Brier 上没有差别（前一版），取 60 km"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
