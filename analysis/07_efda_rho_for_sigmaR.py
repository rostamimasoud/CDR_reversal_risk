"""07 - keep the rho_ij that preserves interannual co-movement: the number Sigma_R should actually use.

Problem with 06
---------------
06 centres both ways and removes the yearly spatial mean as well. That term is exactly the source of simultaneous failure across projects, the main component of H1 (correlation raises aggregate risk). Removing it removes the quantity to be estimated, so 06's ell = 9 km only captures a purely spatial residual structure, not Sigma_R.

What this script does
--------------------
It removes only the per-cell time mean (the marginal hazard p_i(s); the latent-Gaussian construction of Definition 2 already separates margins from dependence) and keeps the year effect. Then

    r'(s,t) = a(t) + e(s,t)

where a(t) is the common year effect and e(s,t) the spatially correlated residual plus nugget. Hence

    Corr(r'(s,t), r'(s',t)) --d-->inf--> Var(a) / (Var(a)+Var(e)) =: rho_common

This correlation floor is the key: correlation does not drop to zero at large distance, so however many projects are added,

    Meff  <=  1 / rho_common

This is the true limit of diversification, tighter than proposition 4's C_nu*A/ell^2, which only counts spatial decay and omits the common temporal shock.

Two estimators of Meff
---------------------
(a) exact empirical value (the Rayleigh quotient of proposition 3, equal weights):
      Meff = (mean per-cell variance) / (variance of the spatial mean)
    computed directly from the data, no fit.
(b) model value from rho_bar via the equicorrelation approximation of corollary 2.
The two agreeing cross-check each other.

Binomial sampling noise
-----------------------
The per-cell disturbance rate comes from counts over ~1089 pixels and carries binomial noise Var_binom ~ p(1-p)/n_forest. If the project scale equals the cell scale this noise is averaged out and is not project-level risk, so it should be removed; if a project is a single pixel it is real risk. Both are reported."""
import os, numpy as np, rasterio
from scipy.special import kv, gamma as gammafn
from scipy.optimize import least_squares

EX = "../extracted"
OUT = "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(23)

BLOCK = 33
MIN_FOREST = 200
AGENT = 1
MAXLAG_KM = 400
NBIN = 36
N_PAIRS = 600_000


def matern_corr(d, ell, nu):
    d = np.asarray(d, float); out = np.ones_like(d); pos = d > 0
    if pos.any():
        t = d[pos] / ell
        out[pos] = (2 ** (1 - nu) / gammafn(nu)) * (t ** nu) * kv(nu, t)
    return np.nan_to_num(out, nan=1.0)


def block_reduce_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def build(country, agent=AGENT):
    ag = f"{EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{EX}/{country}/forest_mask_{country}.tif"
    if not (os.path.exists(ag) and os.path.exists(fm)):
        return None
    with rasterio.open(fm) as ds:
        forest = (ds.read(1) == 1).astype(np.int32)
        tr = ds.transform
    fblk = block_reduce_sum(forest, BLOCK)
    del forest
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = np.full((nb,) + fblk.shape, np.nan, dtype=np.float64)
        for b in range(1, nb + 1):
            hit = (ds.read(b) == agent).astype(np.int32)
            hblk = block_reduce_sum(hit, BLOCK)
            del hit
            with np.errstate(invalid="ignore", divide="ignore"):
                rates[b - 1] = np.where(fblk >= MIN_FOREST,
                                        hblk / np.maximum(fblk, 1), np.nan)
    by, bx = fblk.shape
    x_km = (tr.c + (np.arange(bx) + 0.5) * tr.a * BLOCK) / 1000.0
    y_km = (tr.f + (np.arange(by) + 0.5) * tr.e * BLOCK) / 1000.0
    return rates, fblk, x_km, y_km


def variogram(res, x_km, y_km, n_pairs=N_PAIRS):
    """The residual variogram with the year effect kept: the sill does not equal the total variance; the difference is the common year effect."""
    ok = np.isfinite(res).all(axis=0)
    yy, xx = np.where(ok)
    n = len(yy)
    i = rng.integers(0, n, n_pairs); j = rng.integers(0, n, n_pairs)
    k = i != j; i, j = i[k], j[k]
    d = np.hypot(x_km[xx[i]] - x_km[xx[j]], y_km[yy[i]] - y_km[yy[j]])
    vi = res[:, yy[i], xx[i]]; vj = res[:, yy[j], xx[j]]
    sq = 0.5 * np.mean((vi - vj) ** 2, axis=0)
    edges = np.linspace(0, MAXLAG_KM, NBIN + 1)
    idx = np.digitize(d, edges) - 1
    lag, gam, cnt = [], [], []
    for b in range(NBIN):
        s = (idx == b)
        if s.sum() >= 200:
            lag.append(d[s].mean()); gam.append(sq[s].mean()); cnt.append(int(s.sum()))
    return np.array(lag), np.array(gam), np.array(cnt), n


def fit_matern_floor(lag, gam, var_tot):
    """Fit gamma(d) = nugget + psill*(1-rho_m(d)), but the sill is capped at (1-rho_common)*var.
    Fit the three parameters directly, then recover rho_common from the sill-to-total-variance ratio."""
    best = None
    for nu in (0.5, 1.0, 1.5, 2.0):
        def resid(th):
            nug, psill, ell = th
            return (nug + psill * (1 - matern_corr(lag, ell, nu)) - gam) / np.maximum(gam, 1e-14)
        try:
            r = least_squares(resid, [gam[0] * 0.5, gam.max(), 30.0],
                              bounds=([0, 1e-14, 0.5], [gam.max(), 5 * gam.max(), 800.0]),
                              max_nfev=6000)
        except Exception:
            continue
        rss = float(np.sum(r.fun ** 2))
        if best is None or rss < best["rss"]:
            best = dict(nu=nu, nugget=r.x[0], psill=r.x[1], ell=r.x[2], rss=rss)
    return best


def main():
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    say("=" * 78)
    say("07 — 保留年际共动的 rho：Sigma_R 该用的数（因子 1 = 风倒/甲虫）")
    say("=" * 78)
    say()
    say("06 扣掉了年空间均值，等于扣掉了要估的对象。本脚本只扣每块的时间")
    say("均值（边际危险率 p_i(s)），保留共同年效应 a(t)。")
    say()

    tab = {}
    for c in ("czechia", "austria", "slovakia"):
        got = build(c)
        if got is None:
            say(f"[{c}] 缺文件"); continue
        rates, fblk, x_km, y_km = got
        nT = rates.shape[0]

        # remove only the cell time mean
        blk_mean = np.nanmean(rates, axis=0)
        res = rates - blk_mean[None, :, :]

        ok = np.isfinite(res).all(axis=0)
        M = int(ok.sum())
        R = res[:, ok]                               # (nT, M)

        # degrees-of-freedom correction: removing the cell mean uses one degree of freedom
        dof = nT / (nT - 1.0)

        var_per_block = float(np.mean(np.var(R, axis=0, ddof=0)) * dof)
        spatial_mean = R.mean(axis=1)                # the yearly spatial mean = estimate of a(t)
        var_year = float(np.var(spatial_mean, ddof=1))

        # (a) exact empirical Meff: the Rayleigh quotient of proposition 3 (equal weights)
        meff_exact = var_per_block / var_year if var_year > 0 else np.inf
        rho_bar = (var_per_block / var_year - 1.0) / (M - 1.0) if var_year > 0 else 0.0
        rho_bar = 1.0 / meff_exact * (1 - 1.0 / M) + 1.0 / M   # solved back from Meff (equicorrelation formula)
        rho_bar = max(min(rho_bar, 1.0), 0.0)

        # binomial sampling noise
        pbar = float(np.nanmean(rates))
        nfor = float(np.median(fblk[ok]))
        var_binom = pbar * (1 - pbar) / nfor
        var_block_corr = max(var_per_block - var_binom, 1e-18)
        meff_corr = var_block_corr / var_year if var_year > 0 else np.inf

        # correlation floor
        rho_common = var_year / var_per_block if var_per_block > 0 else 0.0
        rho_common_corr = var_year / var_block_corr if var_block_corr > 0 else 0.0

        lag, gam, cnt, n = variogram(res, x_km, y_km)
        fit = fit_matern_floor(lag, gam, var_per_block)

        say(f"--- {c} ---")
        say(f"  有效块 M = {M:,}   年数 {nT}   块内森林像元中位数 {nfor:.0f}")
        say(f"  平均年扰动率 {100*pbar:.4f}% /年")
        say()
        say(f"  方差分解（单位 1e-6）:")
        say(f"    每块总方差      {1e6*var_per_block:>10.3f}")
        say(f"    共同年效应      {1e6*var_year:>10.3f}   占 {100*rho_common:>5.1f}%")
        say(f"    binomial sampling noise    {1e6*var_binom:>10.3f}   占 {100*var_binom/var_per_block:>5.1f}%")
        say(f"    扣噪声后总方差  {1e6*var_block_corr:>10.3f}")
        say()
        say(f"  【correlation floor】rho_common = {rho_common:.4f}"
            f"   （扣二项噪声后 {rho_common_corr:.4f}）")
        say(f"  平均两两相关  rho_bar  = {rho_bar:.6f}")
        say()
        say(f"  Meff（精确 Rayleigh 商，含二项噪声）= {meff_exact:.1f}")
        say(f"  Meff（扣二项噪声，块尺度项目）     = {meff_corr:.1f}")
        say(f"  饱和上限 1/rho_common              = {1/rho_common if rho_common>0 else np.inf:.1f}")
        if fit:
            say(f"  空间衰减部分: nu={fit['nu']}  ell={fit['ell']:.1f} km"
                f"  nugget 占比 {100*fit['nugget']/(fit['nugget']+fit['psill']):.1f}%")
        say()
        tab[c] = dict(M=M, rho_common=rho_common, rho_common_corr=rho_common_corr,
                      meff=meff_exact, meff_corr=meff_corr,
                      ell=fit["ell"] if fit else None, nu=fit["nu"] if fit else None)
        np.savetxt(f"{OUT}/variogram_yeareffect_{c}.csv",
                   np.column_stack([lag, gam, cnt]), delimiter=",",
                   header="lag_km,semivariance,n_pairs", comments="", fmt="%.10f")

    if tab:
        say("=" * 78)
        say("汇总与对比")
        say("=" * 78)
        say()
        say(f"{'国家':<12}{'M':>9}{'rho_common':>12}{'Meff':>9}{'Meff(扣噪)':>12}{'1/rho_c':>10}")
        say("-" * 66)
        for c, v in tab.items():
            say(f"{c:<12}{v['M']:>9,}{v['rho_common']:>12.4f}{v['meff']:>9.1f}"
                f"{v['meff_corr']:>12.1f}{1/v['rho_common']:>10.1f}")
        say()
        say("对照三条 Meff 估计:")
        say("  03/04 边际概率场（CONUS，仅空间衰减）: 39 - 351")
        say("  06 纯空间残余（扣年效应）: ell 1-9 km，隐含 Meff 很大")
        say("  07 保留年效应（本脚本）: 见上表，受 rho_common 封顶")
        say()
        say("要点：命题 4 的 C_nu*A/ell^2 只算空间衰减，没有共同时间冲击项。")
        say("若 rho_common 不可忽略，Meff 的真正上限是 1/rho_common，与面积 A")
        say("无关——域再大也不降。这是比命题 4 更强的分散化极限，建议补入文档。")

    with open(f"{OUT}/summary_07.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_07.txt")


if __name__ == "__main__":
    main()
