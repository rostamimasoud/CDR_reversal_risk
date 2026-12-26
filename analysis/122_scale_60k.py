"""122 - the Sec. 4.3 scale ("1e6 km2, 10 km, 6 measures, about 60k variables") solved once as specified.

Region: California, Oregon, Washington, Idaho and Montana, 1/12-degree (about 8 km) forest cells (canopy > 10%).
Hazard: wildfire / other natural disturbance (the global split of 113, 1/12 deg), cell annual loss rate shrunk to the state x biome mean (5 pseudo-years), wildfire floored at 0.5 x state x biome mean (as 116; LANDFIRE floor only for the three Pacific states); multipliers ISIMIP3b / CMIP6, SSP3-7.0.
Dependence: North America two-scale annual correlation (67), phi = 0.9 + sigma (fire 0.31, other 0.44), the century correlation matrix assembled by row blocks to save memory.
Measures: all six per cell (one variable per cell per measure): afforestation (with reversal), soil carbon (drought-accelerated release), biochar, wood products, BECCS, DACCS (the last four with capacity 0.6 / 0.4 / 0.5 / 0.3 of the base-paper ceiling, cooling and cost as 112, no reversal).
Problem: minimise cost, neutrality 0.25 x all-afforestation b_infinity, CVaR_0.95 <= 1.2 x the afforestation-only minimum; K = 3000 scenarios.
Solver: the Dantzig-Wolfe column generation of script 96 (24 spatial clusters, the six variables of each cell in one cluster).
Reference: the same problem with the last four merged into four site-independent variables (112/114), and two measures.
Report: variable count, per-step time, peak memory, iterations and columns, cost and composition.
Output: out/summary_122.txt"""
import os
import time
import importlib.util as ilu
import numpy as np
import psutil
import pyogrio
import shapely
import xarray as xr
from scipy.cluster.vq import kmeans2
from scipy.interpolate import RegularGridInterpolator


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m116 = _load("m116", "116_multi_region.py")
m112, m90, m88, m83, m59 = m116.m112, m116.m90, m116.m88, m116.m83, m116.m59
m96 = m112.m96
STATES = tuple(os.environ.get("S122", "CA,OR,WA,ID,MT").split(","))
NCL = 24
SUMMARY = "out/summary_122.txt"
PROC = psutil.Process()
T0 = time.time()
TL = []


def tick(label):
    t = time.time()
    TL.append((label, t - (TL[-1][2] if TL else T0), t, PROC.memory_info().peak_wset / 2 ** 30))
    print(f"[{(t - T0) / 60:6.1f} min，峰值内存 {TL[-1][3]:.1f} GB] {label}", flush=True)


def cells():
    """The 1/12-degree forest cells of the five states; the annual wildfire / other-natural loss rate (canopy fraction), shrunk to the state x biome mean, wildfire floored."""
    g = xr.open_dataset(m59.SRC)
    d = xr.open_dataset("out/wu/gfc_fire_other_global.nc")
    sl = dict(lat=slice(49.6, 31.9), lon=slice(-125.0, -103.9))
    tc = g.tc2000_mean.sel(**sl).values.astype("float64") / 100.0
    bio = g.biome.sel(**sl).values
    lat, lon = g.lat.sel(lat=sl["lat"]).values, g.lon.sel(lon=sl["lon"]).values
    forest = tc > 0.10
    den = np.where(forest, tc, 1.0)
    R = {k: np.where(forest[None], d[f"loss_{k}"].sel(**sl).values.astype("float64") / den[None], np.nan) for k in ("fire", "other")}
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    meta, _, wkb, fields = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
    st, geoms = fields[0], shapely.from_wkb(wkb)
    state = np.full(la2.shape, -1)
    for k, s in enumerate(STATES):
        u = shapely.union_all(geoms[st == s])
        state[shapely.contains_xy(u, lo2, la2)] = k
    ok = forest & (state >= 0) & np.isfinite(R["fire"]).all(0) & np.isfinite(R["other"]).all(0)
    T = R["fire"].shape[0]
    c = dict(lat=la2[ok], lon=lo2[ok], reg=state[ok], state=state[ok], M=int(ok.sum()))
    rm = {k: R[k][:, ok].mean(0) for k in R}
    B = bio[ok]
    for k in R:
        bms = np.empty(c["M"])
        for s in range(len(STATES)):
            for b in np.unique(B[c["reg"] == s]):
                mk = (c["reg"] == s) & (B == b)
                bms[mk] = rm[k][mk].mean() if mk.sum() >= 30 else rm[k][c["reg"] == s].mean()
        sh = (T * rm[k] + m116.SHRINK * bms) / (T + m116.SHRINK)
        c[f"r_{k}"] = np.maximum(sh, m116.FLOOR * bms) if k == "fire" else sh
    return c


class Model:
    def __init__(self, c, scen="ssp370"):
        self.c, self.M = c, c["M"]
        self.binf, self.dl = m90.forest_cooling()
        fn, ff = m116.multipliers(c, "fire", scen)
        on, of = m116.mult_other(c, scen)
        self.Hf, self.pf, _ = m90.path(c["r_fire"], fn, ff)
        self.Ho, self.po, md = m90.path(c["r_other"], on, of)
        self.p = 1 - (1 - self.pf) * (1 - self.po)
        self.bs = m90.soil_cooling(md, 1.0)
        g = np.random.default_rng(122)
        self.Gf = g.standard_normal((self.M, m90.K))
        self.Go = g.standard_normal((self.M, m90.K))


def corr_blocked(md, p, sigma, Tb, fit, block=800):
    """The century correlation matrix, by row blocks (each block temporary array about block x M)."""
    PG = m116.PG
    p = np.clip(p, PG[0], PG[-1])
    f = m116.rc_interp(sigma, sigma, 1.0)
    P = m59.xyz(md.c["lat"], md.c["lon"])
    M = md.M
    C = np.empty((M, M))
    for i0 in range(0, M, block):
        i1 = min(i0 + block, M)
        D = 2 * 6371 * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * P[i0:i1] @ P.T, 0)) / 2, 0, 1))
        g0 = m116.g_annual(m116.two_scale(D, fit), (p[i0:i1, None] + p[None, :]) / 2, Tb)
        del D
        RC = f(np.stack(np.meshgrid(p[i0:i1], p, indexing="ij"), -1).reshape(-1, 2)).reshape(i1 - i0, M)
        C[i0:i1] = RC + (1 - RC) * g0
    np.fill_diagonal(C, 1.0)
    return C


class BlockL:
    """(K, n) scenario-loss matrix, only the first M columns (afforestation) nonzero; for m96.decompose (Lmat @ U, mu @ Lmat)."""
    __array_ufunc__ = None                       # let numpy's mu @ Lmat go through __rmatmul__

    def __init__(self, L, n):
        self.L, self.M, self.shape = L, L.shape[1], (L.shape[0], n)

    def __matmul__(self, U):
        return self.L @ U[:self.M]

    def __rmatmul__(self, mu):
        return np.r_[mu @ self.L, np.zeros(self.shape[1] - self.M)]


def main():
    c = cells()
    md = Model(c)
    M = md.M
    tick(f"格点 {M}（" + "、".join(f"{s} {int((c['reg'] == k).sum())}" for k, s in enumerate(STATES)) + "）")
    Tb = m88.transfer_table(0.9)
    fit = m116.ANN["北美"]
    tick("换算表")
    Cf = corr_blocked(md, md.pf, m90.SIG_FIRE["ssp370"], Tb, fit)
    tick("野火的百年相关矩阵")
    Zf = (m88.m66_chol(Cf) @ md.Gf).T
    del Cf
    tick("野火：特征分解与潜在场")
    Co = corr_blocked(md, np.clip(md.po, 0.03, None), m90.SIG_OTHER["ssp370"], Tb, fit)
    Zo = (m88.m66_chol(Co) @ md.Go).T
    del Co
    tick("其他扰动：相关矩阵、特征分解与潜在场")
    T = np.minimum(m90.rev_time(Zf, md.Hf), m90.rev_time(Zo, md.Ho))
    del Zf, Zo
    L = np.zeros(T.shape)
    hit = T < m90.H
    L[hit] = md.dl[T[hit]]
    del T, hit
    tick("情景损失")
    xy = np.c_[c["lat"], c["lon"] * np.cos(np.deg2rad(c["lat"]))]
    _, lab = kmeans2(xy, NCL, minit="++", seed=96)
    bx = m112.cooling_extra()
    bf = md.binf - L.mean(0)
    B_E = 0.25 * M * md.binf
    cap = 1.2 * m90.min_cvar(L, bf, md.bs, B_E, both=False)
    tick("只造林的最小 CVaR（线性规划）")
    # all six measures per cell
    keys = ("forest", "soil") + m112.EXTRA
    capk = dict(forest=1.0, soil=1.0, **{k: m112.CAPREL[k] for k in m112.EXTRA})
    bk = dict(forest=bf, soil=md.bs, **{k: np.full(M, bx[k] * capk[k]) for k in m112.EXTRA})
    b = np.concatenate([bk[k] for k in keys])
    cvec = np.concatenate([np.full(M, m112.COST_IPCC[k] * capk[k]) for k in keys])
    labels = np.tile(lab, len(keys))
    t = time.time()
    dec = m96.decompose(BlockL(L, len(b)), b, cvec, B_E, cap, labels)
    t6 = time.time() - t
    tick(f"六措施逐格点：列生成（{len(b):,} 个变量）")
    # reference: the last four site-independent (four variables), i.e. 112 / 114
    t = time.time()
    agg = m112.solve(md, L, m112.COST_IPCC, labels=lab, extra=True)
    ta = time.time() - t
    tick("对照：后四种不分地点")
    t = time.time()
    two = m112.solve(md, L, m112.COST_IPCC, labels=lab, extra=False)
    t2 = time.time() - t
    tick("对照：两措施")
    u = dec["u"]
    U = {k: u[i * M:(i + 1) * M] for i, k in enumerate(keys)}
    share = {k: U[k] @ bk[k] for k in keys}
    tot = sum(share.values())
    La = L @ U["forest"]
    full = U["forest"].sum() * md.binf + sum(share[k] for k in keys if k != "forest")
    area = 1.46e6
    L_ = ["=" * 78, "122 — 原方案 §4.3 的规模：五州 1/12° 林地格点，六种措施都逐格点（SSP3-7.0，φ = 0.9 + σ，K = %d）" % m90.K, "=" * 78,
          f"区域：{'、'.join(STATES)}（陆地约 {area / 1e6:.2f} × 10⁶ km²）；林地格点 {M:,}（约 8 km）；百年逆转概率中位 {np.median(md.p):.2f}",
          f"决策变量：六措施逐格点 {len(b):,}（另加 CVaR 的 {m90.K + 1:,} 个）；对照：后四种不分地点 {2 * M + 4:,}；两措施 {2 * M:,}", "",
          "  各步耗时（分钟）与进程峰值内存（GB）："]
    L_ += [f"    {a:40s} {d_ / 60:6.1f}   {mem:5.1f}" for a, d_, _, mem in TL]
    L_ += ["", f"  六措施逐格点：列生成 {dec['iters']} 次迭代、{dec['cols']} 列，{t6 / 60:.1f} 分钟；CVaR 松弛 {dec['slack']:.1e}",
           f"    成本 {dec['cost']:,.0f}（每格点 {dec['cost'] / M:.2f}）；各措施占交付冷却：" + "，".join(f"{m112.LAB[k]} {share[k] / tot:.0%}" for k in keys),
           f"    期望损失 / 全额 {La.mean() / full:.3f}；押金（c = 0.10）/ 期望损失 {np.quantile(La, 0.9) / La.mean():.2f}",
           f"    后四种逐格点的部署：" + "，".join(f"{m112.LAB[k]} {U[k].min():.3f}–{U[k].max():.3f}" for k in m112.EXTRA) + "（各格点相同 = 与不分地点等价）"]
    if agg:
        L_.append(f"  对照（后四种不分地点）：{ta / 60:.1f} 分钟；成本 {agg['cost']:,.0f}，与逐格点相差 {dec['cost'] / agg['cost'] - 1:+.2e}；"
                  + "，".join(f"{m112.LAB[k]} {agg['share'][k]:.0%}" for k in keys))
    if two:
        L_.append(f"  两措施：{t2 / 60:.1f} 分钟；成本 {two['cost']:,.0f}；造林 {two['share']['forest']:.0%}，土壤碳 {two['share']['soil']:.0%}")
    L_ += ["", "读法",
           f"  · 原方案的例子（10⁶ km²、10 km、6 种措施）约 6 万个变量；这里五州 {M:,} 个格点 × 6",
           "  · 后四种没有空间逆转机制、各格点成本相同，逐格点与不分地点的最优解相同（凸幂成本下按格点等分），所以成本差是求解精度的检验",
           "  · 内存的大头是两个 M × M 的相关矩阵与特征分解（每个约 0.9 GB）；列生成的定价对格点可分，变量数只线性地增加计算量"]
    text = "\n".join(L_)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
