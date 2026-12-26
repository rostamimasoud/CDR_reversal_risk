"""83 - the century-scale correlation transfer (plan changes B and C), tested against the year-by-year simulation (change A).

B. keep the single-draw latent field but replace the correlation with the century-scale equivalent rho_tr = g(rho_a; phi, p): rho_a the annual latent correlation, phi the persistence of the common annual shock (AR(1)), p the century reversal probability; g is obtained by simulating two cells' yearly AR(1) and whether each reverses in the century (max_t Y_t > z), then inverting the joint probability by the bivariate normal.
C. add a region-common hazard multiplier m = exp(sigma xi - sigma^2/2), xi ~ N(0,1) shared by the region: the conditional reversal probability p(xi) = 1 - (1 - p)^m (cumulative hazard times m); it represents cross-model climate-response uncertainty and decadal variation; its equivalent latent correlation rho_C(sigma; p_i, p_j) from E[p_i(xi)p_j(xi)] and the margins E[p(xi)] inverted by the bivariate normal (Gauss-Hermite); combine rho_H = rho_C + (1 - rho_C) rho_tr (two independent Gaussian components).
A. test: a 24x24 portfolio (69's setting, Europe annual correlation, uniform deployment), simulated year by year (AR(1) latent field 100 years + common factor), compared with B+C's single-draw Gaussian copula on the compensation ratio and buffer.

Also a reference for sigma: the between-model standard deviation of the log change in the regional mean severe-drought-year probability y15 across 78's 24 CMIP6 models."""
import os
import importlib.util as ilu
import numpy as np
from scipy.stats import norm, multivariate_normal as mvn
from scipy.optimize import brentq


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")

if __import__("os").environ.get("PSI_FEEDBACK", "1") != "0":    # same as the base paper's default climate model (with carbon-climate feedback)
    __import__("psi_feedback").patch(m66)
m69 = _load("m69", "69_latent_remark_numbers.py")
SUMMARY = "out/summary_83.txt"
TABLE = "out/wu/horizon_transfer.npz"
H, K = 100, 3000
PHIS = (0.0, 0.5, 0.8, 0.9, 0.95)
PS = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
RA = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95, 1.0])
GH = np.polynomial.hermite_e.hermegauss(40)           # standard-normal Gauss-Hermite nodes and weights
QGRID = np.linspace(0.0005, 0.9995, 1999)


def latent_from_joint(joint, pi, pj):
    """Bivariate normal: P(X < z_i, Y < z_j) = joint, z = Phi^-1(p), invert the correlation."""
    zi, zj = norm.ppf(pi), norm.ppf(pj)
    f = lambda r: mvn.cdf([zi, zj], mean=[0, 0], cov=[[1, r], [r, 1]]) - joint
    lo, hi = -0.99, 0.999
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return hi
    return brentq(f, lo, hi, xtol=1e-5)


def ar1_max(phi, n, rng, rho=None):
    """The 100-year maxima of n (or n pairs, correlation rho) unit-variance AR(1) series."""
    k = 1 if rho is None else 2
    def innov():
        z = rng.standard_normal((k, n))
        if rho is not None:
            z[1] = rho * z[0] + np.sqrt(1 - rho * rho) * z[1]
        return z
    y = innov()
    m = y.copy()
    s = np.sqrt(1 - phi * phi)
    for _ in range(H - 1):
        y = phi * y + s * innov()
        np.maximum(m, y, out=m)
    return m


def max_quantile_fn(phi, rng):
    if phi >= 1.0:
        return lambda q: norm.ppf(q)
    qv = np.quantile(ar1_max(phi, 400_000, rng)[0], QGRID)
    return lambda q: np.interp(q, QGRID, qv)


def transfer_table(rng):
    """T[phi index, rho_a index, p index] = the century equivalent latent correlation; the last phi is 1 (rho_tr = rho_a)."""
    T = np.empty((len(PHIS) + 1, len(RA), len(PS)))
    T[-1] = RA[:, None]
    for a, phi in enumerate(PHIS):
        Q = max_quantile_fn(phi, rng)
        for b, ra in enumerate(RA):
            if ra in (0.0, 1.0):
                T[a, b] = ra
                continue
            M = ar1_max(phi, 100_000, rng, rho=ra)
            for c, p in enumerate(PS):
                z = Q(1 - p)
                T[a, b, c] = latent_from_joint(np.mean((M[0] > z) & (M[1] > z)), p, p)
        print(f"  换算表 φ = {phi:g} 完成", flush=True)
    return T


def tr_interp(T, ia, ra, p):
    cols = np.stack([np.interp(ra, RA, T[ia, :, j]) for j in range(len(PS))], -1)
    pc = np.clip(p, PS[0], PS[-1])
    j = np.clip(np.searchsorted(PS, pc) - 1, 0, len(PS) - 2)
    w = (pc - PS[j]) / (PS[j + 1] - PS[j])
    take = lambda jj: np.take_along_axis(cols, jj[..., None], -1)[..., 0]
    return (1 - w) * take(j) + w * take(j + 1)


def common_factor(sigma, pi, pj):
    """The common-factor equivalent latent correlation and the two margins."""
    x, wt = GH
    wt = wt / wt.sum()
    m = np.exp(sigma * x - sigma * sigma / 2)
    a, b = 1 - (1 - pi) ** m, 1 - (1 - pj) ** m
    pa, pb = (wt * a).sum(), (wt * b).sum()
    if sigma == 0:
        return 0.0, pa, pb
    return latent_from_joint((wt * a * b).sum(), pa, pb), pa, pb


def sigma_reference():
    """CMIP6 (script 78): the between-model standard deviation of the log change in the regional mean severe-drought-year probability y15."""
    m59 = _load("m59", "59_global_correlation.py")
    m78 = _load("m78", "78_cmip6_spei.py")
    land = m78.land_mask()
    la2 = np.repeat(m78.LAT1[:, None], len(m78.LON1), 1)
    lo2 = np.repeat(m78.LON1[None, :], len(m78.LAT1), 0)
    w = np.cos(np.deg2rad(la2))
    Z = [np.load(f"{m78.DIR}/{f}") for f in sorted(os.listdir(m78.DIR)) if f.endswith(".npz") and not f.startswith("sm_")]
    rows = {}
    for nm, mk in {"全球": land, **{k: f(lo2, la2) & land for k, f in m59.CONTINENTS.items()}}.items():
        rm = lambda a: np.nansum(a[mk] * w[mk]) / np.nansum(np.isfinite(a[mk]) * w[mk])
        out = []
        for i, j in ((1, 1), (2, 1)):                        # SSP2-4.5, SSP5-8.5 late
            lr = np.array([np.log(rm(z["y15"][i, j]) / rm(z["ref_y15"])) for z in Z])
            out.append(lr.std(ddof=1))
        rows[nm] = out
    return rows, len(Z)


def portfolio(T, rng):
    S = m69.setup()
    Ca = m66.corr_of(S["xy"], m69.latent("欧洲"))
    p, M, u = S["p"], S["M"], np.ones(S["M"])
    Lc = m69.chol(Ca)
    xi = rng.standard_normal(K)
    col = np.searchsorted(np.unique(p), p)                   # 24 distinct reversal probabilities
    up = np.unique(p)
    out = []
    for ia, phi in ((0, 0.0), (3, 0.9), (len(PHIS), 1.0)):
        Q = max_quantile_fn(phi, rng)
        if phi >= 1.0:
            Mx = (Lc @ rng.standard_normal((M, K))).T
        else:
            y = (Lc @ rng.standard_normal((M, K))).T
            Mx = y.copy()
            s = np.sqrt(1 - phi * phi)
            for _ in range(H - 1):
                y = phi * y + s * (Lc @ rng.standard_normal((M, K))).T
                np.maximum(Mx, y, out=Mx)
        for sigma in (0.0, 0.3, 0.6):
            mlt = np.exp(sigma * xi - sigma * sigma / 2)[:, None]
            pk = 1 - (1 - p[None]) ** mlt
            IA = (Mx > Q(1 - pk)).astype(float)
            RC = np.empty((len(up), len(up)))
            pb = np.empty(len(up))
            for a in range(len(up)):
                for b in range(a, len(up)):
                    RC[a, b], pb[a], _ = common_factor(sigma, up[a], up[b])
                    RC[b, a] = RC[a, b]
            rc = RC[col][:, col]
            pp = (p[:, None] + p[None, :]) / 2
            CH = rc + (1 - rc) * tr_interp(T, ia, Ca, pp)
            np.fill_diagonal(CH, 1.0)
            Zb = (m69.chol(CH) @ rng.standard_normal((M, K))).T
            IB = (Zb > norm.ppf(1 - pb[col])[None]).astype(float)
            for tag, I, C in (("A+C 逐年模拟", IA, Ca), ("B+C 一次抽样", IB, CH)):
                st = m69.stats(S, u, I * S["psiH"], C)
                La = I @ u
                out.append((phi, sigma, tag, float(CH[~np.eye(M, dtype=bool)].mean()), I.mean(), La.std() / La.mean(),
                            st["r0.95"], st["r0.99"], st["phi10"]))
            print(f"  φ = {phi:g} σ = {sigma:g}：A+C β.95 {out[-2][6]:.2f}，B+C {out[-1][6]:.2f}", flush=True)
    return out


def main():
    rng = np.random.default_rng(83)
    T = transfer_table(rng)
    np.savez_compressed(TABLE, T=T, phis=np.r_[PHIS, 1.0], ra=RA, ps=PS)
    L = ["=" * 78, "83 — 百年尺度相关的换算（改法 B + C）与逐年模拟检验（改法 A）", "=" * 78, "",
         "一　B：年度潜在相关 ρ_a → 百年等效潜在相关 ρ_tr（列为百年逆转概率 p = 0.1 / 0.3 / 0.5）"]
    hdr = f"  {'ρ_a':>5s} " + " ".join(f"{'φ=' + format(ph, 'g'):>17s}" for ph in PHIS)
    L.append(hdr)
    for b, ra in enumerate(RA):
        if ra in (0.0, 1.0):
            continue
        L.append(f"  {ra:5.2f} " + " ".join("  " + "/".join(f"{T[a, b, c]:.2f}" for c in (0, 2, 4)) for a in range(len(PHIS))))
    L += ["  （φ = 1 时 ρ_tr = ρ_a；e 折时间 −1/ln φ：φ = 0.5 约 1 年，0.8 约 4 年，0.9 约 9 年，0.95 约 19 年）", "",
          "二　C：区域共同的危险率倍增因子 exp(σξ − σ²/2) 的等效潜在相关 ρ_C（列 p = 0.1 / 0.3 / 0.5）"]
    for sg in (0.1, 0.2, 0.3, 0.45, 0.6, 1.0):
        L.append(f"  σ = {sg:4.2f}：" + " / ".join(f"{common_factor(sg, p, p)[0]:.3f}" for p in (0.1, 0.3, 0.5)))
    L.append("")
    ref, nmod = sigma_reference()
    L += [f"  σ 的参考值：{nmod} 个 CMIP6 模式间，区域平均重旱年概率 y15 对数变化的标准差（SSP2-4.5 / SSP5-8.5 远期）",
          "  " + "；".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in ref.items()),
          "  （这是干旱指标的跨模式离散度，只作量级参考；森林扰动与火灾危险率的气候响应来源尚未确定）", ""]
    L += ["三　检验：24×24 组合（欧洲年度相关，百年逆转概率 0.10 → 0.50，均匀部署）",
          f"  {'φ':>4s} {'σ':>4s} {'方法':12s} {'平均相关':>8s} {'逆转比例':>8s} {'损失CV':>7s} {'β=0.95':>7s} {'β=0.99':>7s} {'Φ*/E[L]':>8s}"]
    for phi, sg, tag, rho, pm, cv, r95, r99, ph in portfolio(T, rng):
        L.append(f"  {phi:4.1f} {sg:4.1f} {tag:12s} {rho:8.3f} {pm:8.3f} {cv:7.3f} {r95:7.2f} {r99:7.2f} {ph:8.2f}")
    L += ["  「平均相关」为 B+C 一次抽样所用的百年等效相关矩阵的平均（A+C 一行同列为对照）",
          "",
          "读法",
          "  · φ = 1、σ = 0 即方案此前的做法（年度相关直接当百年相关）",
          "  · B+C 与 A+C 接近，说明一次抽样的潜在场只要换用 ρ_H = ρ_C + (1 − ρ_C)·ρ_tr，就能代替逐年模拟；",
          "    差别来自 B 用两格点平均概率查表、以及一次抽样不保留逆转时间的先后"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
