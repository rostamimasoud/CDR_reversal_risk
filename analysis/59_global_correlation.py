"""59 - the common year effect and spatial correlation of global natural disturbance: where the two diversification bounds hold.

Data: loss_nat_gfw of out/wu/gee_global_8km.nc (GFC v1.10 x GFW driver wildfire + other natural, 1/12 deg, 2001-2022, script 58).

Definitions as 47/48: r(s,t) the cell-year natural disturbance rate, denominator the canopy area (cell area x 2000 mean canopy; 47/48 used forest-pixel counts, but the global data lack a per-pixel forest mask, so canopy area is the closest substitute); residual r'(s,t) = r(s,t) minus the cell time mean; var_cell the mean over cells of the residual time variance; var_year the interannual variance of the regional mean residual; rho_c the pairwise mean correlation rho_bar = (rho_hat M - 1)/(M - 1) with rho_hat = var_year / var_cell (finite-sample term removed), and the common-shock bound 1/rho_c; the variogram of the residual with the year effect kept, fitted nugget + Matern (nu in {0.5, 1, 1.5, 2}) giving ell and the spatial bound C_nu A / ell^2 with C_nu = 1/(4 pi nu), A the total effective cell area; effective cells are forest (canopy > 10%) with at least one disturbance year (as 47's "burned at least once").

Differences from 47/48: spherical distance and anchor-neighbour pairing within 400 km; two scales 1/12 deg (8 km) and 2x2-merged 1/6 deg (16 km); two periods 2001-2022 and 2001-2014 (GFC changed algorithm and sensor in 2015); 5x5-degree windows to test whether rho_c changes with region size; and the latent scale, where rho_c is the Pearson correlation of disturbance rates, inverted to the latent Gaussian rho_L by the single-factor model Phi2(c,c;rho_L) - p^2 = rho_c p(1-p), c = Phi^-1(p) (approximate because cell loss is an area fraction, not a 0/1 indicator)."""
import os
import importlib.util as ilu
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq

SRC = "out/wu/gee_global_8km.nc"
SUMMARY = "out/summary_59.txt"
TABLE = "out/wu/global_correlation.csv"
R_EARTH = 6371.0
MAXLAG_KM, NBIN, N_PAIRS = 400.0, 36, 600_000
MIN_CELLS = 300
WIN_DEG, WIN_MIN = 5.0, 100
PERIODS = {"2001–2022": slice(None), "2001–2014": slice(0, 14)}
FOREST_BIOMES = {1: "热带湿润阔叶林", 2: "热带干旱阔叶林", 4: "温带阔叶混交林", 5: "温带针叶林",
                 6: "北方林", 7: "热带草原稀树", 11: "苔原", 12: "地中海林地"}
CONTINENTS = {   # lon-lat boxes, coarse; (lon, lat) -> bool
    "北美": lambda lo, la: (lo < -50) & (la > 15),
    "南美": lambda lo, la: (lo < -30) & (la <= 15),
    "欧洲": lambda lo, la: (lo >= -30) & (lo < 60) & (la >= 35),
    "非洲": lambda lo, la: (lo >= -30) & (lo < 60) & (la < 35),
    "北亚": lambda lo, la: (lo >= 60) & (la >= 50),
    "东亚南亚": lambda lo, la: (lo >= 60) & (la < 50) & ~((lo >= 110) & (la < -10)),
    "大洋洲": lambda lo, la: (lo >= 110) & (la < -10),
}
rng = np.random.default_rng(59)

_s = ilu.spec_from_file_location("e7", "07_efda_rho_for_sigmaR.py")
e7 = ilu.module_from_spec(_s)
_s.loader.exec_module(e7)


def load(k):
    """Return rate(T, ny, nx), lat, lon, biome, forest mask, cell area km2; k = 1 (1/12 deg) or 2 (1/6 deg)."""
    g = xr.open_dataset(SRC)
    loss = g.loss_nat_gfw.values.astype("float64")             # cell area fraction
    tc = g.tc2000_mean.values.astype("float64") / 100.0
    bio = g.biome.values
    lat, lon = g.lat.values, g.lon.values
    if k > 1:
        T, ny, nx = loss.shape
        ny2, nx2 = ny // k * k, nx // k * k
        blk = lambda a: a[..., :ny2, :nx2].reshape(a.shape[:-2] + (ny2 // k, k, nx2 // k, k))
        loss = np.nanmean(blk(loss), axis=(-3, -1))
        tc = np.nanmean(blk(tc), axis=(-3, -1))
        b4 = blk(bio).transpose(0, 2, 1, 3).reshape(ny2 // k, nx2 // k, k * k)
        bio = np.array([[np.bincount(v[np.isfinite(v)].astype(int), minlength=15).argmax()
                         if np.isfinite(v).any() else -1 for v in row] for row in b4], float)
        lat = lat[:ny2].reshape(-1, k).mean(1)
        lon = lon[:nx2].reshape(-1, k).mean(1)
    forest = tc > 0.10
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(forest[None], loss / np.where(forest, tc, 1), np.nan)
    d = np.deg2rad(abs(lat[1] - lat[0]))
    area = (R_EARTH * d) * (R_EARTH * d * np.cos(np.deg2rad(lat)))[:, None] * np.ones(len(lon))[None]
    return rate, lat, lon, bio, forest, area


def latent_rho(rho_c, p):
    """Single-factor Gaussian: Phi2(c,c;rho) - p^2 = rho_c p(1-p), c = Phi^-1(p), invert rho."""
    from scipy.integrate import quad
    if not (0 < p < 1) or rho_c <= 0:
        return np.nan
    c = norm.ppf(p)
    def phi2(r):
        f = lambda z: norm.pdf(z) * norm.cdf((c - np.sqrt(r) * z) / np.sqrt(1 - r)) ** 2
        return quad(f, -9, 9, limit=400, epsabs=1e-14)[0]
    target = rho_c * p * (1 - p) + p * p
    lo, hi = 1e-8, 0.999
    if phi2(hi) < target:
        return hi
    return brentq(lambda r: phi2(r) - target, lo, hi, xtol=1e-6)


def xyz(la, lo):
    la, lo = np.deg2rad(la), np.deg2rad(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def variogram_sphere(R, la, lo, n_anchor=2000, per_bin=10):
    """R: (T, M) residuals. Stratified point pairs by distance bin (at most per_bin pairs per anchor per bin), spherical distance km."""
    P = xyz(la, lo)
    tree = cKDTree(P)
    M = len(la)
    anc = rng.choice(M, min(n_anchor, M), replace=False)
    rad = 2 * np.sin(MAXLAG_KM / R_EARTH / 2)
    edges = np.linspace(0, MAXLAG_KM, NBIN + 1)
    I, J, D = [], [], []
    for a, nb in zip(anc, tree.query_ball_point(P[anc], rad)):
        nb = np.asarray([b for b in nb if b != a])
        if nb.size == 0:
            continue
        d = 2 * R_EARTH * np.arcsin(np.clip(np.linalg.norm(P[nb] - P[a], axis=1) / 2, 0, 1))
        bi = np.digitize(d, edges) - 1
        for b in np.unique(bi):
            s = np.where(bi == b)[0]
            s = rng.choice(s, min(per_bin, s.size), replace=False)
            I.append(np.full(s.size, a)); J.append(nb[s]); D.append(d[s])
    I, J, D = np.concatenate(I), np.concatenate(J), np.concatenate(D)
    sq = 0.5 * np.mean((R[:, I] - R[:, J]) ** 2, axis=0)
    idx = np.digitize(D, edges) - 1
    lag, gam = [], []
    for b in range(NBIN):
        s = idx == b
        if s.sum() >= 200:
            lag.append(D[s].mean()); gam.append(sq[s].mean())
    return np.array(lag), np.array(gam)


def decompose(rate_tm):
    """rate_tm: (T, M). Return the residual, var_cell, var_year, rho_c.
    var_year / var_cell = rho_bar + (1 - rho_bar)/M, rho_bar the (variance-weighted) mean pairwise correlation.
    With M projects Meff is exactly var_cell / var_year; the M -> infinity floor is 1/rho_bar.
    Return rho_bar = (rho_hat M - 1)/(M - 1): at region M in the thousands it equals rho_hat, but within 100 km M is about a hundred
    and not removing the term raises rho_c by about 0.01, the same order as rho_c itself. 47/48's M is also in the thousands, so their values are unaffected."""
    T, M = rate_tm.shape
    R = rate_tm - rate_tm.mean(0, keepdims=True)
    var_cell = float(np.mean(np.var(R, axis=0, ddof=0)) * T / (T - 1.0))
    var_year = float(np.var(R.mean(axis=1), ddof=1))
    if not var_cell > 0:
        return R, var_cell, var_year, np.nan
    rho_hat = var_year / var_cell
    return R, var_cell, var_year, (rho_hat * M - 1.0) / (M - 1.0)


def rho_pair(rate_tm):
    """The equal-weighted mean pairwise correlation of the standardised residuals, the rho_bar of the
    equicorrelated corollary. rho_c (variance-weighted) ~ rho_bar x h, h = ((sum sigma)^2 / sum sigma^2 - 1)/(M - 1)
    measuring cell-variance unevenness; the Rayleigh-quotient M_eff tends to 1/rho_bar as M -> infinity, not 1/rho_c."""
    R = rate_tm - rate_tm.mean(0, keepdims=True)
    s = R.std(0, ddof=1)
    ok = s > 0
    return decompose(R[:, ok] / s[ok])[3]


def region_stats(rate, la2, lo2, area, mask, ysl, fit=True):
    r = rate[ysl][:, mask]                                   # (T, M)
    ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
    r, la, lo, ar = r[:, ok], la2[mask][ok], lo2[mask][ok], area[mask][ok]
    M = r.shape[1]
    if M < MIN_CELLS:
        return None
    R, vc, vy, rho = decompose(r)
    rb = rho_pair(r)
    p = float(np.clip(r.mean(), 1e-9, 0.5))
    p_med = float(np.clip(np.median(r.mean(0)), 1e-9, 0.5))
    sd = R.std(0, ddof=1)
    h = ((sd.sum() ** 2 / (sd ** 2).sum()) - 1) / (M - 1)
    out = dict(M=M, A=float(ar.sum()), p=p, p_med=p_med, rho_c=rho, inv=1 / rho if rho > 0 else np.inf,
               rho_bar=rb, inv_bar=1 / rb if rb > 0 else np.inf, h=h,
               rho_L=latent_rho(rb, p_med))
    # rho_c within 5-degree windows
    key = np.floor(la / WIN_DEG) * 1000 + np.floor(lo / WIN_DEG)
    wr = []
    for k in np.unique(key):
        s = key == k
        if s.sum() >= WIN_MIN:
            wr.append(decompose(r[:, s])[3])
    wr = np.array([w for w in wr if np.isfinite(w)])
    out.update(n_win=len(wr), win_med=float(np.median(wr)) if len(wr) else np.nan,
               win_q25=float(np.percentile(wr, 25)) if len(wr) else np.nan,
               win_q75=float(np.percentile(wr, 75)) if len(wr) else np.nan)
    if fit:
        lag, gam = variogram_sphere(R, la, lo)
        f = e7.fit_matern_floor(lag, gam, vc) if len(lag) > 4 else None
        if f:
            cnu = 1 / (4 * np.pi * f["nu"])
            sb = cnu * out["A"] / f["ell"] ** 2
            out.update(nu=f["nu"], ell=f["ell"], nug=f["nugget"] / (f["nugget"] + f["psill"]),
                       sbound=sb, binds="共同冲击" if out["inv"] < sb else "空间",
                       ell_edge=f["ell"] <= 0.6 or f["ell"] >= 790)
    return out


RADII = (50, 100, 250, 500, 1000, 2000)          # km
N_CENTER = 60


def radius_curve(rate, la2, lo2, mask, ysl):
    """Take random centres in the region and the rho_c within radius D; return {D: (median, 25%, 75%, count)}.
    Directly test whether the 1/rho_c floor is area-independent: if rho_c falls as D grows, the floor depends on the portfolio coverage."""
    r = rate[ysl][:, mask]
    ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
    r, la, lo = r[:, ok], la2[mask][ok], lo2[mask][ok]
    if r.shape[1] < MIN_CELLS:
        return None
    P = xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(r.shape[1], min(N_CENTER, r.shape[1]), replace=False)
    out = {}
    for D in RADII:
        rad = 2 * np.sin(D / R_EARTH / 2)
        nbs = [nb for nb in tree.query_ball_point(P[cen], rad) if len(nb) >= 50]
        v = np.array([decompose(r[:, nb])[3] for nb in nbs])
        u = np.array([rho_pair(r[:, nb]) for nb in nbs])
        ok = np.isfinite(v) & np.isfinite(u)
        v, u = v[ok], u[ok]
        if len(v) >= 10:
            out[D] = (np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v),
                      np.median(u), np.percentile(u, 25), np.percentile(u, 75))
        else:
            out[D] = (np.nan, np.nan, np.nan, len(v), np.nan, np.nan, np.nan)
    return out


def main():
    import pandas as pd
    rows, curves = [], []
    for k, lab in ((2, "1/6°"), (1, "1/12°")):
        rate, lat, lon, bio, forest, area = load(k)
        la2 = np.repeat(lat[:, None], len(lon), 1)
        lo2 = np.repeat(lon[None, :], len(lat), 0)
        for pname, ysl in PERIODS.items():
            for cn, cf in CONTINENTS.items():
                cm = cf(lo2, la2) & forest
                for b, bn in [(0, "全部林地")] + list(FOREST_BIOMES.items()):
                    m = cm if b == 0 else cm & (bio == b)
                    st = region_stats(rate, la2, lo2, area, m, ysl, fit=(pname == "2001–2022"))
                    if st:
                        rows.append(dict(scale=lab, period=pname, continent=cn, biome=bn, **st))
                        if lab == "1/6°" and b in (0, 6):
                            rc = radius_curve(rate, la2, lo2, m, ysl)
                            for D, (md, q1, q3, n, ub, u1, u3) in (rc or {}).items():
                                curves.append(dict(period=pname, continent=cn, biome=bn, D_km=D,
                                                   rho_med=md, rho_q25=q1, rho_q75=q3, n=n,
                                                   rbar_med=ub, rbar_q25=u1, rbar_q75=u3))
                        print(f"{lab:5s} {pname} {cn:6s} {bn:8s} M={st['M']:6d} ρc={st['rho_c']:.4f}"
                              f" 1/ρc={st['inv']:7.1f} ρ̄={st['rho_bar']:.4f} 1/ρ̄={st['inv_bar']:6.1f} ρL={st['rho_L']:.3f}"
                              + (f" ℓ={st['ell']:6.1f} km 空间界={st['sbound']:9.0f} → {st['binds']}"
                                 if 'ell' in st else ""), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE, index=False, encoding="utf-8-sig")
    cv = pd.DataFrame(curves)
    cv.to_csv(TABLE.replace(".csv", "_radius.csv"), index=False, encoding="utf-8-sig")
    report(df, cv)
    return df, cv


def report(df, cv):
    L = ["=" * 78, "59 — 全球自然扰动的共同年份效应与空间相关（GFC × GFW，脚本 58 数据）", "=" * 78, "",
         "两种相关口径（区别见 rho_pair 的说明）：",
         "  ρ̄   标准化后两两相关的等权平均，即方案推论 equicorrelated 的 ρ̄；M_eff 的地板是 1/ρ̄",
         "  ρc  方差加权（var_year/var_cell，47/48 与方案 def:common-shock 的估计式）≈ ρ̄ × h；",
         "      h 衡量格点方差的不均匀；1/ρc 比正确的地板 1/ρ̄ 高 ρ̄/ρc 倍（相关与方差无关时约 1/h 倍）", ""]
    def tab(sub, title):
        L.append(title)
        L.append(f"{'大区':6s} {'生物群区':8s} {'格点':>6s} {'p中位%/yr':>9s} {'ρ̄':>7s} {'1/ρ̄':>5s} {'ρc':>7s} {'1/ρc':>5s}"
                 f" {'h':>5s} {'ρL':>6s} {'ℓ km':>6s} {'块金':>5s} {'空间界':>8s} {'起作用':>6s}")
        for _, r in sub.iterrows():
            ell = f"{r.ell:6.1f}" if np.isfinite(r.get("ell", np.nan)) else "     -"
            sb = r.get("sbound", np.nan)
            binds = "-" if not np.isfinite(sb) else ("共同冲击" if r.inv_bar < sb else "空间")
            L.append(f"{r.continent:6s} {r.biome:8s} {r.M:6d} {r.p_med*100:9.4f} {r.rho_bar:7.4f} {r.inv_bar:5.0f}"
                     f" {r.rho_c:7.4f} {r.inv:5.0f} {r.h:5.2f} {r.rho_L:6.3f} {ell} {r.get('nug', np.nan)*100:4.0f}%"
                     f" {sb:8.0f} {binds:>6s}")
        L.append("")
    main = df[(df.scale == "1/6°") & (df.period == "2001–2022")]
    tab(main, "一　主表：1/6°（约 16 km，与脚本 47/48 同尺度），2001–2022；「起作用」按 1/ρ̄ 与空间界比较")
    unres = main[(main.ell < 16) | main.ell_edge.astype(bool)] if "ell" in main else main.iloc[:0]
    L += [f"1/ρ̄ 范围 {main.inv_bar.min():.0f}–{main.inv_bar.max():.0f}，中位 {main.inv_bar.median():.0f}；"
          f"1/ρc 中位 {main.inv.median():.0f}；h 中位 {main.h.median():.2f}（范围 {main.h.min():.2f}–{main.h.max():.2f}）",
          f"ℓ 小于格点尺度或顶到拟合边界的 {len(unres)} 个（空间界不可信）", ""]
    key = ["continent", "biome"]
    a = main.set_index(key).rho_bar
    b = df[(df.scale == "1/6°") & (df.period == "2001–2014")].set_index(key).rho_bar
    j = (b / a).dropna()
    L += ["二　时段敏感性：ρ̄(2001–2014) / ρ̄(2001–2022)，1/6°",
          f"  中位 {j.median():.2f}，范围 {j.min():.2f}–{j.max():.2f}；> 1.5 或 < 0.67 的："
          + "，".join(f"{c}{bn} {v:.2f}" for (c, bn), v in j.items() if v > 1.5 or v < 0.67), ""]
    c8 = df[(df.scale == "1/12°") & (df.period == "2001–2022")].set_index(key).rho_bar
    s = (c8 / a).dropna()
    L += ["三　尺度敏感性：ρ̄(1/12°) / ρ̄(1/6°)，2001–2022",
          f"  中位 {s.median():.2f}，范围 {s.min():.2f}–{s.max():.2f}", ""]
    L.append("四　ρ̄ 随组合覆盖半径 D 的变化（1/6°，2001–2022，60 个随机中心的中位数；括号内为 1/ρ̄）")
    L.append(f"{'大区':6s} {'生物群区':8s} " + " ".join(f"{D:>13d}" for D in RADII))
    for (cn, bn), g in cv[cv.period == "2001–2022"].groupby(key, sort=False):
        g = g.set_index("D_km").rbar_med
        L.append(f"{cn:6s} {bn:8s} " + " ".join(
            f"{g.get(D, np.nan):7.4f}({1/g.get(D, np.nan):4.0f})" if np.isfinite(g.get(D, np.nan)) else f"{'-':>13s}"
            for D in RADII))
    L.append("")
    L.append("  对数斜率 d ln ρ̄ / d ln D（100–2000 km）；对照方差加权 ρc 的斜率：")
    for (cn, bn), g in cv[cv.period == "2001–2022"].groupby(key, sort=False):
        g = g.set_index("D_km")
        x = [D for D in RADII if D >= 100 and g.rbar_med.get(D, 0) > 0 and g.rho_med.get(D, 0) > 0]
        if len(x) >= 4:
            k1 = np.polyfit(np.log(x), np.log([g.rbar_med[D] for D in x]), 1)[0]
            k2 = np.polyfit(np.log(x), np.log([g.rho_med[D] for D in x]), 1)[0]
            L.append(f"    {cn:6s} {bn:8s} ρ̄ {k1:+.2f}   ρc {k2:+.2f}")
    L += ["",
          "读法",
          "  · 1/ρ̄ 是等权组合在该范围内无论摊多少项目都降不下去的有效独立数上限",
          "  · 若 ρ̄ 随 D 下降，「地板与面积无关」只在固定覆盖范围内成立，扩大地理范围仍能分散",
          "  · ρL 由 ρ̄ 与格点年扰动率中位数按单因子高斯反解，是代入方案闭式的潜在相关（近似）"]
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

if __name__ == "__main__":
    main()
