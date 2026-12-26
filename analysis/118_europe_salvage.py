"""118 - sensitivity of European natural disturbance being classed as harvest (multi-region portfolio, following 117's main setting: three mechanisms, SSP3-7.0 land use, calibrated).

Problem: the GFC x GFW drivers class 88% of European forest loss as harvest; salvage logging after windthrow and insect outbreaks is largely in there, so 116/117's European natural-disturbance hazard is a lower bound.
Method: add a fraction f of the European harvest loss rate (fraction of canopy, 2001-2022 mean, 1/6 deg, shrunk to the region x biome mean, as 116) to other natural disturbance (windthrow and insects belong to this mechanism: same correlation structure, drought multiplier and sigma); f = 0 (main), 0.1, 0.25, 0.5. Other regions unchanged. f has no direct observation, so the values are an envelope, not an estimate; a data-driven version needs a European disturbance-attribution map.
Output: out/summary_118.txt"""
import importlib.util as ilu
import numpy as np
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m117 = _load("m117", "117_multi_region_landuse.py")
m116, m90, m88, m59 = m117.m116, m117.m90, m117.m88, m117.m59
REG, NR = m116.REG, m116.NR
EU = REG.index("欧洲")
FS = (0.0, 0.1, 0.25, 0.5)
SUMMARY = "out/summary_118.txt"


def logging_rate(c):
    """The harvest-class loss rate of the sampled European cells (the 117.obs_level definition with loss_logging)."""
    rate, lat, lon, bio, forest, area = m59.load(2)
    del rate
    g = xr.open_dataset(m59.SRC)
    d = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc")
    den = np.where(forest, m116.blk2(g.tc2000_mean.values.astype("float64") / 100.0), 1.0)
    T = d.sizes["year"]
    acc = np.zeros(forest.shape)
    for t in range(T):
        acc += m116.blk2(np.nan_to_num(d.loss_logging.isel(year=t).values.astype("float64")))
    rm = np.where(forest, acc / T / den, np.nan)
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    ii = np.rint((lat[0] - c["lat"]) / (lat[0] - lat[1])).astype(int)
    jj = np.rint((c["lon"] - lon[0]) / (lon[1] - lon[0])).astype(int)
    mk = m59.CONTINENTS[REG[EU]](lo2, la2) & forest & np.isfinite(rm)
    R, B = rm[mk], bio[mk]
    s = c["reg"] == EU
    bs = bio[ii[s], jj[s]]
    bm = np.array([R[B == b].mean() if (B == b).sum() >= 30 else R.mean() for b in bs])
    out = np.zeros(c["M"])
    out[s] = (T * np.nan_to_num(rm[ii[s], jj[s]]) + m116.SHRINK * bm) / (T + m116.SHRINK)
    return out


def main():
    c = m116.cells()
    m117.LUModel(c)                                  # the same call order as 117 (the random-number state is unchanged)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    rl = logging_rate(c)
    s = c["reg"] == EU
    L = ["=" * 78, "118 — 欧洲清理采伐的敏感性：欧洲「采伐」类损失的比例 f 计入其他自然扰动（117 主口径，五区 × %d）" % m116.N_PER, "=" * 78,
         f"欧洲抽样格点：其他自然扰动率中位 {np.median(c['r_other'][s]):.4%}/年，采伐类损失率中位 {np.median(rl[s]):.3%}/年、均值 {rl[s].mean():.3%}/年；"
         f"野火率中位 {np.median(c['r_fire'][s]):.4%}/年", "",
         f"  {'f':>5s} │ {'欧洲百年 p 中位':>10s} {'均值':>5s} │ {'欧洲单独押金/全额':>10s} │ {'五区 E[L]/全额':>9s} {'押金/全额':>7s} {'分散比':>6s} {'非预期':>6s} │ "
         f"{'两措施 成本/格点':>8s} │ " + " ".join(f"{r:>4s}" for r in REG) + f" │ {'六措施 造林':>6s} {'欧洲份额':>6s} {'成本/格点':>6s}"]
    for f in FS:
        c2 = dict(c)
        c2["r_other"] = c["r_other"] + f * rl
        md = m117.LUModel(c2, lu=dict(scen=m117.SCEN_MAIN))
        Lx, Cx = m117.losses3(md, 0.9, tables)
        U, dt, du = m116.diversification(md, Lx, Cx)
        o2 = m116.optimum(md, Lx, np.arange(md.M), False, 4)
        o6 = m116.optimum(md, Lx, np.arange(md.M), True, 4)
        a, e = U["五区"], U[REG[EU]]
        t2 = (f"{o2['cost_cell']:8.2f} │ " + " ".join(f"{v:4.0%}" for v in o2["reg_units"])) if o2 else "求解失败"
        t6 = f"{o6['share']['forest']:6.0%} {o6['reg_units'][EU]:8.0%} {o6['cost_cell']:7.2f}" if o6 else "求解失败"
        L.append(f"  {f:5.2f} │ {np.median(md.p[s]):14.2f} {md.p[s].mean():5.2f} │ {m117.full_cooling(e):17.1%} │ {a['EL']:12.3f} "
                 f"{m117.full_cooling(a):9.1%} {dt:6.3f} {du:6.3f} │ {t2} │ {t6}")
        print(L[-1], flush=True)
        m116.log(f"f = {f}")
    L += ["", "读法",
          "  · f 是欧洲「采伐」类损失中实为风倒、虫害后清理采伐的比例；没有直接观测，表中取值是包络",
          "  · 加入的部分属于其他自然扰动：同一相关结构、同一干旱倍增因子（欧洲远期 3.13）与 σ（0.33），所以到本世纪后期放大约三倍",
          "  · 只改欧洲；北美等区的清理采伐同样存在，但那里自然扰动已占损失的一半以上"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
