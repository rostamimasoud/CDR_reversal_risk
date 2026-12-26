"""79 - sensitivity to tail dependence: how much the compensation-ratio premium and the newsvendor buffer change when the Gaussian copula is replaced by a t copula.

1. Estimate the t-copula degrees of freedom nu, from 67's threshold scan. Under a Gaussian copula the correlation inverted with different event thresholds should be the same; under a t copula the apparent correlation inverted with the Gaussian formula rises as events become rarer (p smaller), and the rise is set by nu. For each nu, given the true correlation r and margin p, the t-copula joint exceedance probability P(U1 > 1-p, U2 > 1-p) is computed by Monte Carlo (4 million pairs) and inverted by the bivariate normal to the apparent correlation r_G(p; r, nu). For each distance bin (20 / 100 / 500 km) choose r so that r_G + the estimation bias best matches the observed at three thresholds; the nu minimising the three-bin squared error is the estimate. The estimation bias is taken from 67's Gaussian simulation (larger for smaller p; +0.04 to +0.13 at 20 km), interpolated in log p. nu = infinity is Gaussian.

2. Portfolio example (as 69: 24x24, 16 km, hazard 0.10 to 0.50, beta = 0.95, K = 3000), correlation the Europe (and Oceania) latent two-scale fit (67). Two ways to set the t-copula correlation: match - each pair's t-copula true correlation is chosen so that at the main threshold (67 Europe p = 0.045) it gives the same joint exceedance probability as 67's Gaussian apparent correlation, so the two models agree on the "simultaneous frequency of 1% events" and differ only at the extreme tail (the comparable choice); no-match - use 67's correlation directly as the t-copula correlation (high, an upper bound).

t-copula sampling: Z = L G / sqrt(W/nu), W ~ chi2_nu one per scenario (the common scale factor, i.e. multivariate t)."""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist, multivariate_normal as mvn
from scipy.optimize import brentq


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")
m69 = _load("m69", "69_latent_remark_numbers.py")
SUMMARY = "out/summary_79.txt"
NUS = (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 30.0, np.inf)
RGRID = np.linspace(0.0, 0.98, 50)
DISTS = (20, 100, 500)
# 67 threshold scan (raw inverted values, not bias-corrected): {region: [(median p, rho_L@20, @100, @500), ...]}, thresholds 0.1% / 1% / 5%
SCAN = {"北美": [(0.273, .652, .249, .131), (0.136, .706, .247, .092), (0.091, .746, .279, .104)],
        "欧洲": [(0.364, .750, .491, .260), (0.091, .877, .544, .363), (0.045, .955, .677, .491)],
        "北亚": [(0.273, .643, .336, .150), (0.136, .721, .405, .188), (0.091, .770, .439, .206)],
        "南美": [(0.409, .680, .387, .268), (0.091, .870, .627, .474), (0.045, .953, .728, .541)],
        "大洋洲": [(0.318, .673, .305, .205), (0.136, .852, .546, .404), (0.045, .918, .620, .472)]}
# 67's Gaussian simulation bias (estimate - truth), 20 / 100 / 500 km
BIAS_P = np.array([0.045, 0.09, 0.30])
BIAS = {20: np.array([0.125, 0.087, 0.037]), 100: np.array([0.055, 0.032, 0.025]), 500: np.array([0.025, 0.022, 0.022])}
MAIN_P = {"欧洲": 0.045, "大洋洲": 0.091}     # the median p of 67's main (1% threshold)


def bias(p, d):
    return float(np.interp(np.log(p), np.log(BIAS_P), BIAS[d]))


def gauss_apparent(joint, p):
    """The correlation giving the same joint exceedance probability under the bivariate normal."""
    q = norm.ppf(1 - p)
    f = lambda r: mvn.cdf([-q, -q], mean=[0, 0], cov=[[1, r], [r, 1]]) - joint
    if f(-0.99) > 0:
        return -0.99
    if f(0.999) < 0:
        return 0.999
    return brentq(f, -0.99, 0.999, xtol=1e-5)


def apparent_tables(ps, rng, n=4_000_000):
    """{nu: {p: r_G on RGRID}}."""
    Z1, Z2 = rng.standard_normal((2, n))
    out = {}
    for nu in NUS:
        if np.isinf(nu):
            out[nu] = {p: RGRID.copy() for p in ps}
            continue
        s = np.sqrt(rng.chisquare(nu, n) / nu)
        X1 = Z1 / s
        q = {p: tdist.ppf(1 - p, nu) for p in ps}
        tab = {p: np.empty(len(RGRID)) for p in ps}
        for k, r in enumerate(RGRID):
            X2 = (r * Z1 + np.sqrt(1 - r * r) * Z2) / s
            for p in ps:
                tab[p][k] = gauss_apparent(np.mean((X1 > q[p]) & (X2 > q[p])), p)
        out[nu] = tab
        print(f"  ν = {nu:g} 表观相关表完成", flush=True)
    return out


def fit_nu(region, tables):
    """Return {nu: (SSE, {d: r_true})}."""
    rows = SCAN[region]
    res = {}
    for nu, tab in tables.items():
        sse, rt = 0.0, {}
        for j, d in enumerate(DISTS):
            obs = np.array([r[1 + j] for r in rows])
            pred = np.stack([tab[r[0]] + bias(r[0], d) for r in rows])     # (3, len(RGRID))
            e = ((pred - obs[:, None]) ** 2).sum(0)
            k = int(np.argmin(e))
            sse += e[k]
            rt[d] = RGRID[k]
        res[nu] = (sse, rt)
    return res


def losses_t(S, C, G, W, nu):
    Z = (m69.chol(C) @ G).T
    if np.isinf(nu):
        return (Z > norm.ppf(1 - S["p"])[None]).astype(float) * S["psiH"]
    Z = Z / np.sqrt(W / nu)[:, None]
    return (Z > tdist.ppf(1 - S["p"], nu)[None]).astype(float) * S["psiH"]


def matched(C, tab_p):
    """Convert the Gaussian apparent correlation C to the t-copula true correlation (same joint exceedance probability at the main p)."""
    Ct = np.interp(C, np.maximum.accumulate(tab_p), RGRID)       # Monte Carlo noise can cause slight non-monotonicity
    np.fill_diagonal(Ct, 1.0)
    return Ct


def solve(S, loss):
    mc = m66.min_cvar_lp(loss, S["b"], S["cap"], S["B_E"], m66.BETA)
    return m66.solve_osqp(loss, S["b"], S["cost"], S["cap"], S["B_E"], m66.BETA, 1.20 * mc["cvar"])


def main():
    rng = np.random.default_rng(79)
    ps = sorted({r[0] for v in SCAN.values() for r in v} | set(MAIN_P.values()))
    tables = apparent_tables(ps, rng)
    L = ["=" * 78, "79 — 尾部相依的敏感性：t copula 替换高斯 copula", "=" * 78, "",
         "一　由阈值扫描估 t copula 的自由度 ν（误差平方和越小越好；ν = ∞ 即高斯）",
         f"{'大区':6s} " + " ".join(f"{('∞' if np.isinf(n) else f'{n:g}'):>7s}" for n in NUS) + f" │ {'ν̂':>4s} {'高斯/最优':>8s}  真实相关@20/100/500"]
    nu_hat = {}
    for reg in SCAN:
        res = fit_nu(reg, tables)
        best = min(res, key=lambda n: res[n][0])
        nu_hat[reg] = best
        L.append(f"{reg:6s} " + " ".join(f"{res[n][0]:7.4f}" for n in NUS)
                 + f" │ {('∞' if np.isinf(best) else f'{best:g}'):>4s} {res[np.inf][0] / res[best][0]:8.1f}  "
                 + "/".join(f"{res[best][1][d]:.2f}" for d in DISTS))
        print(L[-1], flush=True)
    L.append("  例：t(ν) 与高斯在 p = 0.045 下的表观相关，真实相关 0.30 时："
             + "，".join(f"ν={n:g} → {np.interp(0.30, RGRID, tables[n][0.045]):.2f}" for n in (3.0, 5.0, 10.0)))
    L.append("")

    S = m69.setup()
    G = rng.standard_normal((S["M"], m66.K))
    W = {nu: rng.chisquare(nu, m66.K) for nu in NUS if not np.isinf(nu)}
    W[np.inf] = None
    hdr = (f"  {'情形':28s} {'状态':>7s} {'平均ρ':>6s}" + "".join(f" {'β=' + format(b, '.2f'):>7s}" for b in m69.BETAS)
           + f" {'Φ*/E[L] .10':>11s} {'.05':>5s}")
    L += ["二　组合算例（24×24，16 km；比值 = 交付降温均值 / 其 (1−β) 分位数 = α^risk/α）"]
    for reg in ("欧洲", "大洋洲"):
        CG = m66.corr_of(S["xy"], m69.latent(reg))
        nh = nu_hat[reg]
        cases = [("高斯", np.inf, CG)]
        if not np.isinf(nh):
            cases.append((f"t(ν̂={nh:g})，匹配", nh, matched(CG, tables[nh][MAIN_P[reg]])))
            cases.append((f"t(ν̂={nh:g})，不匹配（上限）", nh, CG))
        if reg == "欧洲":
            for nu in (10.0, 5.0, 3.0):
                if nu != nh:
                    cases.append((f"t(ν={nu:g})，匹配", nu, matched(CG, tables[nu][MAIN_P[reg]])))
        L += [f"  {reg}（67 潜在两尺度拟合；主口径 p = {MAIN_P[reg]}）", hdr]
        uG = None
        for nm, nu, C in cases:
            loss = losses_t(S, C, G, W[nu], nu)
            r = solve(S, loss)
            if uG is None:
                uG = r["u"]
            s = m69.stats(S, r["u"], loss, C)
            L.append(f"  {nm:28s} {r['status']:>7s} {s['rho_mean']:6.3f}" + "".join(f" {s[f'r{b}']:7.2f}" for b in m69.BETAS)
                     + f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
            print(L[-1], flush=True)
            if nu == nh and "匹配" in nm and "不" not in nm:
                s2 = m69.stats(S, uG, loss, C)
                L.append(f"  {'  部署固定为高斯最优解':26s} {'—':>7s} {s2['rho_mean']:6.3f}" + "".join(f" {s2[f'r{b}']:7.2f}" for b in m69.BETAS)
                         + f" {s2['phi10']:11.2f} {s2['phi05']:5.2f}")
        L.append("")
    L += ["读法",
          "  · 「匹配」的 t copula 与高斯在主口径事件（≥ 1% 树冠）的同时发生频率上一致，差别只来自更极端处的尾部相依",
          "  · ν 的估计只用了三个阈值、三个距离段，且依赖 67 的偏差模拟；作为量级判断，不作精确估计",
          "  · 多元 t 用一个共同尺度因子，远处格点也有尾部相依；实际的尾部相依可能随距离衰减，此时影响介于高斯与本表之间"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
