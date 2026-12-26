"""117 - the multi-region portfolio with a third reversal mechanism, land-use conversion (Sec. 4.1 land-use change risk).

On the same 5 regions x 1000 cells as 116 (same cells and random numbers), forest conversion is added to wildfire and other natural disturbance:
  hazard (main): LUH2 v2f SSP3-7.0 (AIM, script 117a) forest-to-cropland/pasture/rangeland/urban conversion (0.25 deg, three periods 2016-30, 2031-50, 2051-2100, with 2101-2120 using the last), times the regional calibration k (GFC deforestation + shifting cultivation / LUH2 historical deforestation, script 76); 0.25-degree cells without forest in LUH2 2015 are filled with the region median.
  sensitivity: uncalibrated (raw LUH2); observed cell level (GFC deforestation + shifting 2001-2022, shrunk to the region x biome mean) with the LUH2 regional time shape; SSP1-2.6 / SSP2-4.5 / SSP5-8.5 land use (climate still SSP3-7.0); cross-mechanism correlation with wildfire rho_x = 0.5; the between-scenario spread as a common multiplier (sigma_r = log standard deviation of the regional cumulative hazard over the four scenarios, kappa = 1).
  dependence: within region the observed-deforestation latent two-scale fit (76, part three; Europe, northern Asia and Oceania borrow South America's fit as their conversion hazard is very low), cross-region annual correlation 0, persistence phi as the main setting; no common multiplier in the main setting (LUH2 has one model per scenario).
  soil carbon: unaffected by forest conversion (the measure sits on cropland).
Output: out/summary_117.txt, out/wu/multi_region_lu.npz"""
import csv
import os
import importlib.util as ilu
import numpy as np
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m116 = _load("m116", "116_multi_region.py")
m90, m88, m83, m59, m112 = m116.m90, m116.m88, m116.m83, m116.m59, m116.m112
REG, NR, PG = m116.REG, m116.NR, m116.PG
PER = ((2016, 2030), (2031, 2050), (2051, 2100))
SUMMARY, OUT = "out/summary_117.txt", "out/wu/multi_region_lu.npz"
log = m116.log


def lu_data():
    Z = dict(np.load("out/wu/luh2_ssp_hazard.npz"))
    if os.path.exists("out/wu/luh2_ssp370_hazard.npz"):
        Z.update(np.load("out/wu/luh2_ssp370_hazard.npz"))
    return Z


LUZ = lu_data()
SCEN_MAIN = "SSP370" if "SSP370_h_2016_2030" in LUZ else "SSP245"
SCENS = [s for s in ("SSP126", "SSP245", "SSP370", "SSP585") if f"{s}_h_2016_2030" in LUZ]


def deforest_fits():
    rows = {r["continent"]: r for r in csv.DictReader(open("out/wu/deforest_latent_two_scale.csv", encoding="utf-8-sig"))}
    f = lambda r: {k: float(rows[r][k]) for k in ("a1", "l1", "a2", "l2")}
    return {r: ((f(r), r) if r in rows else (f("南美"), "南美")) for r in REG}


FITS = deforest_fits()


_NN = {}


def lu_index(c):
    """The 0.25-degree LUH2 cell of each 1/6-degree cell; the nearest valid cell when the containing one is outside 76 forest cells (0.25-degree mean canopy <= 10% or no LUH2 2015 forest)."""
    key = id(c)
    if key not in _NN:
        from scipy.spatial import cKDTree
        i = np.clip(np.floor((90 - c["lat"]) / 0.25).astype(int), 0, 719)
        j = np.clip(np.floor((c["lon"] + 180) / 0.25).astype(int), 0, 1439)
        valid = np.isfinite(LUZ["SSP245_h_2016_2030"]) & np.isfinite(LUZ["k_map"])
        miss = ~valid[i, j]
        vi, vj = np.nonzero(valid)
        d, nn = cKDTree(m59.xyz(89.875 - 0.25 * vi, -179.875 + 0.25 * vj)).query(m59.xyz(c["lat"][miss], c["lon"][miss]))
        i, j = i.copy(), j.copy()
        i[miss], j[miss] = vi[nn], vj[nn]
        dist = np.zeros(c["M"])
        dist[miss] = 2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1))
        _NN[key] = (i, j, miss, dist)
    return _NN[key]


def lu_cells(c, scen, cal=True):
    """(3, M) annual conversion rate per period (missing cells take the nearest valid 0.25-degree cell)."""
    i, j, miss, _ = lu_index(c)
    H = np.stack([LUZ[f"{scen}_h_{a}_{b}"][i, j] for a, b in PER]).astype("float64")
    if cal:
        H = H * LUZ["k_map"][i, j].astype("float64")[None]
    return np.nan_to_num(H), miss


def obs_level(c):
    """The observed cell deforestation + shifting annual rate (canopy fraction, 1/6 deg, 2001-2022), shrunk to the region x biome mean (as 116)."""
    rate, lat, lon, bio, forest, area = m59.load(2)
    del rate
    g = xr.open_dataset(m59.SRC)
    d = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc")
    den = np.where(forest, m116.blk2(g.tc2000_mean.values.astype("float64") / 100.0), 1.0)
    T = d.sizes["year"]
    acc = np.zeros(forest.shape)
    for t in range(T):
        x = (np.nan_to_num(d.loss_deforest.isel(year=t).values.astype("float64"))
             + np.nan_to_num(d.loss_shifting.isel(year=t).values.astype("float64")))
        acc += m116.blk2(x)
    rm = np.where(forest, acc / T / den, np.nan)
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    ii = np.rint((lat[0] - c["lat"]) / (lat[0] - lat[1])).astype(int)
    jj = np.rint((c["lon"] - lon[0]) / (lon[1] - lon[0])).astype(int)
    out = np.empty(c["M"])
    for k, r in enumerate(REG):
        mk = m59.CONTINENTS[r](lo2, la2) & forest & np.isfinite(rm)
        R, B = rm[mk], bio[mk]
        s = c["reg"] == k
        bs = bio[ii[s], jj[s]]
        bm = np.array([R[B == b].mean() if (B == b).sum() >= 30 else R.mean() for b in bs])
        out[s] = (T * np.nan_to_num(rm[ii[s], jj[s]]) + m116.SHRINK * bm) / (T + m116.SHRINK)
    return out


class LUModel(m116.MultiModel):
    def __init__(self, c, lu=None, **kw):
        super().__init__(c, **kw)
        self.lu = lu
        self.Gl = np.random.default_rng(1161).standard_normal((self.M, m90.K))
        self.pl = np.zeros(self.M)
        if lu is None:
            return
        H, self.lu_miss = lu_cells(c, lu.get("scen", SCEN_MAIN), lu.get("cal", True))
        if lu.get("level") == "obs":
            shape = np.ones_like(H)
            for k in range(NR):
                mk = c["reg"] == k
                m0 = H[0, mk].mean()
                if m0 > 0:
                    shape[:, mk] = (H[:, mk].mean(1) / m0)[:, None]
            H = c["lu_obs"][None] * shape
        yrs = 2021 + np.arange(m90.H)
        h = np.minimum(H[np.where(yrs <= 2030, 0, np.where(yrs <= 2050, 1, 2))], 0.99)
        self.hl = H
        self.Hl = np.cumsum(-np.log1p(-h), 0)
        self.pl = 1 - np.exp(-self.Hl[-1])
        self.p = 1 - (1 - self.pf) * (1 - self.po) * (1 - self.pl)


def corr_lu(md, phi, tables, sig=None):
    """The century latent correlation of forest conversion: within-region two-scale (observed-deforestation fit) plus an optional common multiplier (kappa = 1); cross-region annual correlation 0."""
    p = np.clip(np.clip(md.pl, 0.03, None), PG[0], PG[-1])
    C = np.empty((md.M, md.M))
    for a, ia in enumerate(md.idx):
        for b in range(a, NR):
            ib = md.idx[b]
            pi, pj = p[ia], p[ib]
            if a == b:
                ra = m116.two_scale(m88.gc_dist(md.c["lat"][ia], md.c["lon"][ia]), FITS[REG[a]][0])
            else:
                ra = np.zeros((len(ia), len(ib)))
            g0 = m116.g_annual(ra, (pi[:, None] + pj[None, :]) / 2, tables[phi])
            RC = 0.0
            if sig is not None:
                f = m116.rc_interp(sig[a], sig[b], 1.0)
                RC = f(np.stack(np.meshgrid(pi, pj, indexing="ij"), -1).reshape(-1, 2)).reshape(len(pi), len(pj))
            Bk = RC + (1 - RC) * g0
            C[np.ix_(ia, ib)] = Bk
            C[np.ix_(ib, ia)] = Bk.T
    np.fill_diagonal(C, 1.0)
    return C


def losses3(md, phi, tables, rho_l=0.0, lu_sig=None, **kw):
    """The scenario cooling loss of the three mechanisms (K, M): the reversal time is the earliest of the three; rho_l the land-use/wildfire latent-field correlation."""
    Cf = m116.corr(md, "fire", phi, tables, **kw)
    Zf = (m88.m66_chol(Cf) @ md.Gf).T
    T = m90.rev_time(Zf, md.Hf)
    Co = m116.corr(md, "other", phi, tables, **kw)
    T = np.minimum(T, m90.rev_time((m88.m66_chol(Co) @ md.Go).T, md.Ho))
    del Co
    if md.lu is not None:
        Cl = corr_lu(md, phi, tables, lu_sig)
        Zl = rho_l * Zf + np.sqrt(1 - rho_l ** 2) * (m88.m66_chol(Cl) @ md.Gl).T
        del Cl
        T = np.minimum(T, m90.rev_time(Zl, md.Hl))
    L = np.zeros(T.shape)
    hit = T < m90.H
    L[hit] = md.dl[T[hit]]
    return L, Cf


def full_cooling(U):
    return U["q90"] / (U["EL_abs"] / U["EL"])


def vrow3(nm, md, L, Cf):
    """Pooled five regions: the risk metrics and diversification ratio of uniform afforestation; the two- and six-measure optima (CVaR <= 10% of the target)."""
    U, dt, du = m116.diversification(md, L, Cf)
    a = U["五区"]
    o2 = m116.optimum(md, L, np.arange(md.M), False, 4)
    o6 = m116.optimum(md, L, np.arange(md.M), True, 4)
    t2 = (f"{o2['cost_cell']:6.2f} {o2['buf']:5.2f} │ " + " ".join(f"{v:4.0%}" for v in o2["reg_units"])) if o2 else "求解失败"
    t6 = f"{o6['share']['forest']:5.0%} {o6['cost_cell']:6.2f}" if o6 else "求解失败"
    s = (f"  {nm:26s} │ {np.median(md.pl[md.idx[3]]):5.2f} {np.mean(md.pl):6.3f} │ {a['EL']:6.3f} {a['r0.95']:5.2f} {a['phi1']:5.2f} "
         f"{full_cooling(a):6.1%} │ {dt:5.3f} {du:5.3f} │ {t2} │ {t6}")
    return s, U, o2, o6


VHDR = (f"  {'情形':26s} │ {'南美p土':>5s} {'均值p土':>6s} │ {'E[L]/全额':>6s} {'α.95':>5s} {'Φ*/E':>5s} {'押金/全额':>6s} │ {'分散比':>5s} {'非预期':>5s} │ "
        f"{'两措施 成本/格点':>6s} {'Φ*/E':>5s} │ " + " ".join(f"{r:>4s}" for r in REG) + f" │ {'六措施 造林':>5s} {'成本/格点':>6s}")


def lu_sigma(c):
    """Between-scenario spread: the log standard deviation of each region cumulative conversion hazard (2021-2120, calibrated) over the four (or three) scenarios."""
    yrs = 2021 + np.arange(m90.H)
    idx = np.where(yrs <= 2030, 0, np.where(yrs <= 2050, 1, 2))
    X = []
    for s in SCENS:
        H, _ = lu_cells(c, s, True)
        cum = -np.log1p(-np.minimum(H[idx], 0.99)).sum(0)
        X.append([np.log(max(cum[c["reg"] == k].mean(), 1e-6)) for k in range(NR)])
    return np.minimum(np.array(X).std(0, ddof=1), SIG_CAP)


SIG_CAP = 1.0      # for near-zero-hazard regions (Europe, northern Asia) the between-scenario log spread is meaningless, so cap it; their conversion probability is below 1% and the cap does not affect the result


def main():
    c = m116.cells()
    md0 = LUModel(c)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    c["lu_obs"] = obs_level(c)
    md = LUModel(c, lu=dict(scen=SCEN_MAIN))
    log(f"模型（土地利用主情景 {SCEN_MAIN}，可用情景 {SCENS}）")
    sig = lu_sigma(c)
    L = ["=" * 78, f"117 — 多区域组合加入土地利用转换（五区 × {m116.N_PER} 格点，同 116；气候 SSP3-7.0，土地利用 {SCEN_MAIN}，φ = 0.9 + σ）", "=" * 78, "",
         "  各大区的林地转换危险率（标定后；年率为格点中位数）与百年逆转概率",
         f"  {'大区':6s} │ {'借邻格':>6s} {'距离km':>6s} │ {'2016–30':>8s} {'2051–2100':>9s} {'观测2001–22':>10s} │ {'p土 中位':>7s} {'均值':>6s} │ "
         f"{'p合计：无土地利用':>10s} {'加入后':>6s} │ {'情景间σ':>6s} │ 相关拟合"]
    for k, r in enumerate(REG):
        i = md.idx[k]
        L.append(f"  {r:6s} │ {md.lu_miss[i].mean():8.0%} {np.median(lu_index(c)[3][i][md.lu_miss[i]]) if md.lu_miss[i].any() else 0:7.0f} │ {np.median(md.hl[0, i]):8.3%} {np.median(md.hl[2, i]):9.3%} {np.median(c['lu_obs'][i]):10.3%} │ "
                 f"{np.median(md.pl[i]):8.3f} {np.mean(md.pl[i]):6.3f} │ {np.median(md0.p[i]):17.2f} {np.median(md.p[i]):6.2f} │ {sig[k]:7.2f} │ {FITS[r][1]}")
    print("\n".join(L), flush=True)
    Lm, Cf = losses3(md, 0.9, tables)
    log("主口径情景损失")
    U, d_tot, d_ul = m116.diversification(md, Lm, Cf)
    L += ["", "一、各大区内均匀造林与五区合并（加入土地利用）", m116.UHDR] + [m116.urow(nm, mt) for nm, mt in U.items()]
    L += [f"  五区合并的押金 / 各大区押金之和 = {d_tot:.3f}；只算非预期部分 = {d_ul:.3f}"]
    L += ["", f"二、最优组合（CVaR ≤ {m116.CAPF:.0%} × 中性目标）", m116.OHDR]
    opt = {}
    for ex, tag in ((False, "两措施"), (True, "六措施")):
        for k, r in enumerate(REG):
            opt[(tag, r)] = m116.optimum(md, Lm, md.idx[k], ex, 12)
            L.append(m116.orow(f"{tag}，只在{r}", opt[(tag, r)]))
        opt[(tag, "五区")] = m116.optimum(md, Lm, np.arange(md.M), ex, 4)
        L.append(m116.orow(f"{tag}，五区合并", opt[(tag, "五区")]))
        ok = [opt[(tag, r)] for r in REG]
        if all(o is not None for o in ok) and opt[(tag, "五区")] is not None:
            sc, sq = sum(o["cost"] for o in ok), sum(o["q90"] for o in ok)
            pool = np.quantile(sum(Lm[:, md.idx[k]] @ o["uf"] for k, o in enumerate(ok)), 0.90)
            L.append(f"  {tag}：合并成本 / 各区单独之和 = {opt[(tag, '五区')]['cost'] / sc:.3f}；押金 / 各区押金之和 = "
                     f"{opt[(tag, '五区')]['q90'] / sq:.3f}；各区单独最优只共用押金池 = {pool / sq:.3f}")
        print("\n".join(L[-8:]), flush=True)
    log("主口径最优")
    L += ["", "三、与 116 的比较与敏感性（五区合并）", VHDR]
    rows = {}
    for nm, mdx, kw in (("无土地利用（116 主口径）", md0, {}), (f"主口径：{SCEN_MAIN} 标定", md, {})):
        Lx, Cx = (Lm, Cf) if mdx is md else losses3(mdx, 0.9, tables, **kw)
        s, *rows[nm] = vrow3(nm, mdx, Lx, Cx)
        L.append(s)
        print(s, flush=True)
    del Lm, Cf
    var = [("κ = 0（共同倍增因子跨区独立）", None, dict(kappa=0), 0.9), ("κ = 1（跨区完全共享）", None, dict(kappa=1), 0.9),
           ("σ = 0（没有气候响应不确定性）", None, dict(sig_on=False), 0.9), ("φ = 0", None, {}, 0.0), ("φ = 1", None, {}, 1.0),
           ("未标定（原始 LUH2）", dict(lu=dict(scen=SCEN_MAIN, cal=False)), {}, 0.9),
           ("水平取格点观测", dict(lu=dict(scen=SCEN_MAIN, level="obs")), {}, 0.9)]
    var += [(f"土地利用情景 {s}", dict(lu=dict(scen=s)), {}, 0.9) for s in SCENS if s != SCEN_MAIN]
    var += [("与野火相关 ρ_x = 0.5", None, dict(rho_l=0.5), 0.9), ("情景间离散作共同倍增因子", None, dict(lu_sig=sig), 0.9)]
    for nm, mkw, lkw, phi in var:
        mdx = md if mkw is None else LUModel(c, **mkw)
        Lx, Cx = losses3(mdx, phi, tables, **lkw)
        s, *rows[nm] = vrow3(nm, mdx, Lx, Cx)
        L.append(s)
        print(s, flush=True)
        log(nm)
    L += ["", "读法",
          "  · p土 = 百年内林地被转换的概率（格点尺度：格点内被转换的林地比例，不区分项目是否在被转换的那部分）",
          "  · 标定系数 k 按大区取 GFC（毁林 + 轮垦）/ LUH2 历史毁林（2001–2014）：南美 0.50、北美 0.31、欧洲 0.07、北亚 0.11、大洋洲 0.32",
          "  · 「水平取格点观测」用 1/6° 格点的观测毁林率替代 LUH2 的降尺度空间格局（76 显示两者在南美的空间相关只有 +0.11），时间形状仍取 LUH2",
          "  · 土壤碳不受林地转换影响；六措施中后四种没有空间逆转机制，所以土地利用只通过造林进入"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    U0 = rows["无土地利用（116 主口径）"][0]
    o2, o6 = opt[("两措施", "五区")], opt[("六措施", "五区")]
    keys = REG + ("五区",)
    np.savez(OUT, regions=np.array(REG), lat=c["lat"], lon=c["lon"], reg=c["reg"], p=md.p, pl=md.pl, p0=md0.p,
             uni_q90=np.array([U[r]["q90"] for r in keys]), uni_el=np.array([U[r]["EL_abs"] for r in keys]),
             uni_full=np.array([U[r]["EL_abs"] / U[r]["EL"] for r in keys]),
             uni0_q90=np.array([U0[r]["q90"] for r in keys]), uni0_el=np.array([U0[r]["EL_abs"] for r in keys]),
             reg2=o2["reg_units"] if o2 else np.nan, reg6=o6["reg_units"] if o6 else np.nan,
             reg2_0=rows["无土地利用（116 主口径）"][1]["reg_units"], div=np.array([d_tot, d_ul]), sig=sig, scen=SCEN_MAIN)
    log("完成")


if __name__ == "__main__":
    main()
