"""81 - whether the annual-event correlation can stand in for the century reversal correlation (Sec. 3.1 latent field vs our estimate).

Problem: the definition's latent field Z(s) is drawn once for the whole accounting period (a century), the reversal 1{T < T_H}, and the between-project correlation is that century-scale correlation; we (60/67/70/74/76/77) estimate the synchrony of annual events. The two agree only if the common shock is perfectly persistent; with independent common shocks the century averages them out and the century correlation is much lower; with multi-year persistence (decadal climate, trends) it is in between.

1. Simulation (as 69: 24x24, 16 km, century reversal probability 0.10 to 0.50, the Europe latent two-scale as the annual correlation): the annual latent field Y_t = phi Y_{t-1} + sqrt(1-phi^2) eta_t, eta_t with the annual correlation C; cell i reverses in the century iff max_{t<=100} Y_it > z_i, z_i set so the reversal probability is exactly p100_i (calibrated by single-cell simulation for each phi), so all settings have the same marginal reversal probabilities and only the time structure of the correlation differs; phi = 1 is the current approach. Report the compensation ratio (beta = 0.95 / 0.99), the buffer Phi*/E[L], the coefficient of variation of the total loss, and the mean pairwise correlation of the century reversal indicators.

2. Persistence in the data: the first-order autocorrelation and variance ratio VR(k) = Var(k-year mean) / (Var(year)/k) of each region's annual common-shock series (the standardised cell mean, or the log of the regional total); VR > 1 means multi-year persistence, = 1 independent years. Series: GFC natural disturbance (2001-2022), GFED5 forest fire (2001-2020), California CAL FIRE (1950-2024), Australia GA forest (1990-2023)."""
import importlib.util as ilu
import numpy as np
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")
m69 = _load("m69", "69_latent_remark_numbers.py")
SUMMARY = "out/summary_81.txt"
H = 100
K = 3000
PHIS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)


def max_quantiles(phi, probs, rng, n=200_000):
    """The century-maximum quantile of a single-cell unit-variance AR(1): P(max > z) = p100."""
    if phi >= 1.0:
        return norm.ppf(1 - probs)
    y = rng.standard_normal(n)
    m = y.copy()
    s = np.sqrt(1 - phi * phi)
    for _ in range(H - 1):
        y = phi * y + s * rng.standard_normal(n)
        np.maximum(m, y, out=m)
    return np.quantile(m, 1 - probs)


def simulate(S, C, phi, rng):
    """Return the (K, M) century reversal indicators."""
    Lc = m69.chol(C)
    p = S["p"]
    z = max_quantiles(phi, p, rng)
    M = len(p)
    y = (Lc @ rng.standard_normal((M, K))).T
    if phi >= 1.0:
        return (y > z[None]).astype(float)
    m = y.copy()
    s = np.sqrt(1 - phi * phi)
    for _ in range(H - 1):
        y = phi * y + s * (Lc @ rng.standard_normal((M, K))).T
        np.maximum(m, y, out=m)
    return (m > z[None]).astype(float)


def persistence(a):
    """First-order autocorrelation (raw, detrended) and overlapping-window variance ratios VR(2), VR(5)."""
    a = np.asarray(a, float)
    t = np.arange(len(a)) - (len(a) - 1) / 2
    d = a - a.mean() - t * (t @ (a - a.mean())) / (t @ t)
    r1 = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]
    def vr(x, k):
        s = np.convolve(x - x.mean(), np.ones(k), "valid")
        return s.var(ddof=1) / (k * x.var(ddof=1))
    return r1(a), r1(d), vr(d, 2), vr(d, 5), len(a)


def series():
    out = {}
    m59 = _load("m59", "59_global_correlation.py")
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    for cn, f in m59.CONTINENTS.items():
        r = rate[:, f(lo2, la2) & forest]
        r = r[:, np.isfinite(r).all(0) & (r.std(0) > 0)]
        z = (r - r.mean(0)) / r.std(0)
        out[f"GFC 自然扰动 {cn}（2001–2022）"] = z.mean(1)
    g = np.load("out/wu/gfed5_forest_annual.npz")
    glat = 89.875 - 0.25 * np.arange(720)
    glon = -179.875 + 0.25 * np.arange(1440)
    gla, glo = np.repeat(glat[:, None], 1440, 1), np.repeat(glon[None, :], 720, 0)
    for cn, f in m59.CONTINENTS.items():
        tot = g["forest"][:, f(glo, gla)].sum(1)
        out[f"GFED5 林地过火 {cn}（2001–2020）"] = np.log(np.maximum(tot, 1e-6))
    m34 = _load("m34", "34_g10_retro.py")
    d, _ = m34.read_dbf(m34.DBF, {"YEAR_", "GIS_ACRES"})
    yrs = np.array([int(float(v)) if v.replace(".", "", 1).isdigit() else -1 for v in d["YEAR_"]])
    ac = np.array([float(v) if v else np.nan for v in d["GIS_ACRES"]], float)
    ca = np.array([np.nansum(ac[yrs == y]) for y in range(1950, 2025)])
    ca = np.maximum(ca, 1.0)
    out["加州 CAL FIRE（1950–2024）"] = np.log(ca)
    out["加州 CAL FIRE（2000–2024）"] = np.log(ca[50:])
    m80 = _load("m80", "80_au_validation.py")
    frac, years, *_r, forest_au, land = m80.au_forest_cells()
    lf = (frac[:, forest_au] * 256.0).sum(1)[years <= 2023]
    out["澳洲 GA 林地（1990–2023）"] = np.log(lf)
    out["澳洲 GA 林地（2000–2023）"] = np.log(lf[10:])
    return out


def main():
    rng = np.random.default_rng(81)
    S = m69.setup()
    C = m66.corr_of(S["xy"], m69.latent("欧洲"))
    u = np.ones(S["M"])
    L = ["=" * 78, "81 — 年度事件的相关能否代替百年逆转的相关", "=" * 78, "",
         "一　模拟：年度潜在场 AR(1)，持续系数 φ；边际百年逆转概率各情形相同（0.10 → 0.50）；均匀部署",
         "    年度相关 = 欧洲潜在两尺度拟合（67），格点平均 0.229；φ = 1 即方案现在的做法",
         f"  {'φ':>5s} {'e 折时间(年)':>11s} {'百年指示变量平均相关':>18s} {'损失CV':>7s} {'β=0.95':>7s} {'β=0.99':>7s} {'Φ*/E[L] .10':>11s} {'.05':>5s}"]
    for phi in PHIS:
        I = simulate(S, C, phi, rng)
        loss = I * S["psiH"]
        s = m69.stats(S, u, loss, C)
        cc = np.corrcoef(I.T)
        rbar = cc[~np.eye(len(cc), dtype=bool)].mean()
        La = loss @ u
        ef = "∞" if phi >= 1 else ("0" if phi == 0 else f"{-1 / np.log(phi):.0f}")
        L.append(f"  {phi:5.2f} {ef:>11s} {rbar:18.3f} {La.std() / La.mean():7.3f} {s['r0.95']:7.2f} {s['r0.99']:7.2f}"
                 f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
        print(L[-1], flush=True)
    L += ["", "二　数据中共同冲击的持续性（一阶自相关 r1 原始 / 去趋势；方差比 VR 用去趋势序列；n 年的 r1 标准误约 1/√n）",
          f"  {'序列':34s} {'n':>3s} {'r1':>6s} {'r1去趋势':>8s} {'VR(2)':>6s} {'VR(5)':>6s}"]
    for nm, a in series().items():
        r1, r1d, v2, v5, n = persistence(a)
        L.append(f"  {nm:34s} {n:3d} {r1:+6.2f} {r1d:+8.2f} {v2:6.2f} {v5:6.2f}")
        print(L[-1], flush=True)
    L += ["",
          "读法",
          "  · 若数据的 r1 接近 0、VR 接近 1，共同冲击逐年独立，对应模拟中的 φ ≈ 0：百年尺度的相关远低于年度相关，",
          "    把年度相关直接当百年相关（φ = 1）会高估组合风险；趋势或年代际变化会让实际情形偏向 φ 较大的一侧",
          "  · 20 年左右的记录估不出年代际持续性：VR(5) 只有约 4 个独立窗口；加州 1950 年后的记录不完整，长序列的持续性部分来自记录增长",
          "  · 气候变化造成的区域共同上升，在给定情景下是确定的趋势，不进入相关；跨模式、跨情景的不确定性才进入"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
