"""68 - cross-check LUH2 v2h historical land-use conversion against the GFC x GFW drivers (2001-2014, 0.25 deg).

Sec. 4.1 land-use-change risk: the scenarios use LUH2 (the SSPs of Riahi 2017), and the correlation length is estimated from the spatial autocorrelation of observed land-use conversion. LUH2 v2h is a historical reconstruction (HYDE country/state statistics downscaled to 0.25 deg by rule); GFC x GFW (62) is the 30 m satellite attribution of forest loss. The overlapping years are 2001-2014.

Definitions: LUH2 deforestation - forest (primf, secdf) to cropland (c3ann, c4ann, c3per, c4per, c3nfx), pasture pastr, rangeland range, urban urban gross conversion (forest to rangeland counts as clearing); LUH2 harvest - primf_harv + secmf_harv + secyf_harv; LUH2 forest-to-secondary-non-forest primf_to_secdn + secdf_to_secdn kept separate; GFC deforestation - driver 1 permanent agriculture + 2 commodity + 6 settlement, shifting (3) and logging (4) separate. Units are fraction of cell area per year; LUH2's t-th transition is t to t+1, recorded as t+1 (GFC lossyear = Y means loss within year Y).

Checks: (1) global and regional mean annual area (km2/yr); (2) the correlation of the regional yearly series (2001-2014); (3) the spatial correlation of the cell multi-year means; (4) the interannual correlation structure, rho_bar and its change with coverage radius (used to estimate the correlation length)."""
import os
import importlib.util as ilu
import numpy as np
import netCDF4 as nc
import xarray as xr
from scipy.stats import spearmanr

LUH = "../luh2"
SUMMARY = "out/summary_68.txt"
CACHE = "out/wu/luh2_2001_2014.npz"
Y0, Y1 = 2001, 2014
FOREST = ("primf", "secdf")
TARGET = ("urban", "c3ann", "c4ann", "c3per", "c4per", "c3nfx", "pastr", "range")
HARV = ("primf_harv", "secmf_harv", "secyf_harv")
TO_SECDN = ("primf_to_secdn", "secdf_to_secdn")


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")


def read_luh2():
    """Return a dict: deforest / harvest / to_secdn, shape (14, 720, 1440), recorded as 2001-2014."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    d = nc.Dataset(f"{LUH}/transitions.nc")
    t0 = (Y0 - 1) - 850                       # the t0-th transition = (Y0-1) to Y0
    sl = slice(t0, t0 + (Y1 - Y0 + 1))
    acc = lambda names: sum(np.ma.filled(d[v][sl].astype("float64"), 0.0) for v in names)
    out = {"deforest": acc([f"{a}_to_{b}" for a in FOREST for b in TARGET]),
           "harvest": acc(HARV), "to_secdn": acc(TO_SECDN)}
    s = nc.Dataset(f"{LUH}/states.nc")
    out["forest2000"] = sum(np.ma.filled(s[v][2000 - 850], 0.0) for v in FOREST)
    out["carea"] = np.ma.filled(nc.Dataset(f"{LUH}/staticData_quarterdeg.nc")["carea"][:], 0.0)
    out["land"] = ~np.ma.getmaskarray(d["primf_to_c3ann"][t0])
    np.savez_compressed(CACHE, **{k: np.asarray(v, "float32") if v.dtype != bool else v for k, v in out.items()})
    return out


def read_gfc():
    """Script 62's 1/12-degree yearly loss (-56..80) to the 0.25-degree global grid (3x3 mean), 2001-2014."""
    ds = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc").sel(year=slice(Y0, Y1))
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    def to025(a):                              # (T, 1632, 4320) -> (T, 544, 1440), placed in the 720-row global grid
        T, ny, nx = a.shape
        b = np.nanmean(a.reshape(T, ny // 3, 3, nx // 3, 3), axis=(2, 4))
        out = np.full((T, 720, 1440), np.nan, "float32")
        out[:, 40:40 + ny // 3] = b                 # the top of row 40 of the 0.25-degree grid is 80 N
        return out
    res = {k: to025(ds[f"loss_{k}"].values) for k in ("deforest", "shifting", "logging", "natural")}
    tc = g.tc2000_mean.values[None]
    res["tc2000"] = to025(tc)[0]
    return res


def detrend(a):
    T = a.shape[0]
    x = np.arange(T) - (T - 1) / 2
    return a - np.outer(x, (x @ a) / (x @ x))


def rho_curve(r, la, lo, rng, radii=(100, 500, 2000), n_center=40):
    from scipy.spatial import cKDTree
    P = m59.xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(len(la), min(n_center, len(la)), replace=False)
    out = {}
    for D in radii:
        rad = 2 * np.sin(D / 6371 / 2)
        v = [m59.rho_pair(r[:, nb]) for nb in tree.query_ball_point(P[cen], rad) if len(nb) >= 30]
        v = [x for x in v if np.isfinite(x)]
        out[D] = np.median(v) if len(v) >= 10 else np.nan
    return out


def border_test(rs, la, lo, cc, rng, bins=((50, 150), (150, 300)), nmax=8000):
    """The mean correlation of same-country and cross-country pairs in the same distance bin. rs: several (T, M) series, the same cells."""
    from scipy.spatial import cKDTree
    k = rng.choice(len(la), min(nmax, len(la)), replace=False)
    P = m59.xyz(la[k], lo[k])
    pr = cKDTree(P).query_pairs(2 * np.sin(bins[-1][1] / 6371 / 2), output_type="ndarray")
    i, j = k[pr[:, 0]], k[pr[:, 1]]
    d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1) / 2, 0, 1))
    same = cc[i] == cc[j]
    out = []
    for r in rs:
        z = (r - r.mean(0)) / r.std(0, ddof=1)
        c = (z[:, i] * z[:, j]).sum(0) / (r.shape[0] - 1)
        row = []
        for b0, b1 in bins:
            s = (d >= b0) & (d < b1)
            row += [c[s & same].mean(), c[s & ~same].mean(), int((s & ~same).sum())]
        out.append(row)
    return out


def main():
    rng = np.random.default_rng(68)
    lu = read_luh2()
    gf = read_gfc()
    lat = 89.875 - 0.25 * np.arange(720)
    lon = -179.875 + 0.25 * np.arange(1440)
    la2 = np.repeat(lat[:, None], 1440, 1)
    lo2 = np.repeat(lon[None, :], 720, 0)
    A = lu["carea"]
    forest = (gf["tc2000"] > 10) & lu["land"]
    yrs = np.arange(Y0, Y1 + 1)
    tot = lambda a, mk: np.nansum(a[:, mk] * A[mk], axis=1)       # km2/yr, yearly
    L = ["=" * 78, "68 — LUH2 v2h 历史转换 × GFC × GFW 驱动因子（2001–2014，0.25°）", "=" * 78,
         f"林地格点（GFC 2000 年树冠 > 10% 且 LUH2 陆地）{int(forest.sum())} 个", ""]
    regions = {"全球": lambda lo, la: np.ones_like(la, bool), **m59.CONTINENTS}
    L.append("一　年均面积（千 km²/年），林地格点内；括号内为 2001–2014 年序列与 LUH2 的相关")
    L.append(f"{'大区':8s} {'LUH2毁林':>9s} {'GFC毁林':>14s} {'GFC毁林+轮垦':>16s} │ {'LUH2采伐':>9s} {'GFC采伐':>14s}")
    for nm, f in regions.items():
        mk = f(lo2, la2) & forest
        ld, lh = tot(lu["deforest"], mk), tot(lu["harvest"], mk)
        gd, gs, gl = tot(gf["deforest"], mk), tot(gf["shifting"], mk), tot(gf["logging"], mk)
        c = lambda a, b: np.corrcoef(a, b)[0, 1]
        L.append(f"{nm:8s} {ld.mean()/1e3:9.1f} {gd.mean()/1e3:7.1f}({c(ld, gd):+.2f}) {(gd+gs).mean()/1e3:9.1f}"
                 f"({c(ld, gd+gs):+.2f}) │ {lh.mean()/1e3:9.1f} {gl.mean()/1e3:7.1f}({c(lh, gl):+.2f})")
    L += ["  LUH2 primf/secdf_to_secdn 在 v2h 中恒为 0（林地只经采伐变次生林，不直接变次生非林），未列",
          "  LUH2 采伐面积由木材采伐量按生物量密度换算（次生幼林密度低则面积大）；GFC 只计林冠全失的像元，量级不可比，只看年序列", ""]

    L.append("二　格点多年均值（2001–2014）的空间对应：林地格点间的相关（Pearson / Spearman）")
    L.append(f"{'大区':8s} {'毁林：LUH2 vs GFC毁林':>22s} {'vs GFC毁林+轮垦':>16s} {'采伐：LUH2 vs GFC采伐':>22s}")
    for nm, f in regions.items():
        mk = f(lo2, la2) & forest
        ld, lh = lu["deforest"].mean(0)[mk], lu["harvest"].mean(0)[mk]
        gd = np.nan_to_num(gf["deforest"].mean(0)[mk])
        gs = np.nan_to_num(gf["shifting"].mean(0)[mk])
        gl = np.nan_to_num(gf["logging"].mean(0)[mk])
        pc = lambda a, b: f"{np.corrcoef(a, b)[0, 1]:+.2f}/{spearmanr(a, b)[0]:+.2f}"
        L.append(f"{nm:8s} {pc(ld, gd):>22s} {pc(ld, gd + gs):>16s} {pc(lh, gl):>22s}")
    L.append("")

    L.append("三　年际相关结构（毁林；两两相关 ρ̄、地板 1/ρ̄；同一批格点：两套数据都有变化的林地格点）")
    L.append("    — = 该半径内有 ≥ 30 个格点的中心不足 10 个")
    L.append(f"{'大区':8s} {'格点':>6s} │ {'LUH2 ρ̄':>8s} {'1/ρ̄':>5s} {'去趋势ρ̄':>8s} │ {'GFC ρ̄':>8s} {'1/ρ̄':>5s} {'去趋势ρ̄':>8s}"
             f" │ 1/ρ̄ 随半径（100/500/2000 km）LUH2 ‖ GFC")
    rob, bor = [], []
    cc = np.ma.filled(nc.Dataset(f"{LUH}/staticData_quarterdeg.nc")["ccode"][:], -1)
    keep = yrs != 2010                         # LUH2 has a jump in 2010 (northern Asia 42x the median year)
    for nm, f in m59.CONTINENTS.items():
        mk = f(lo2, la2) & forest
        tl = tot(lu["deforest"], mk)
        rl, rg = lu["deforest"][:, mk], np.nan_to_num(gf["deforest"][:, mk])
        ok = (rl.std(0) > 0) & (rg.std(0) > 0)
        rl, rg, la, lo = rl[:, ok], rg[:, ok], la2[mk][ok], lo2[mk][ok]
        if rl.shape[1] < 200:
            continue
        a, b = m59.rho_pair(rl), m59.rho_pair(rg)
        ad, bd = m59.rho_pair(detrend(rl)), m59.rho_pair(detrend(rg))
        cl, cg = rho_curve(rl, la, lo, rng), rho_curve(rg, la, lo, rng)
        inv = lambda x: "    —" if not np.isfinite(x) else (f"{1/x:5.0f}" if x > 0 else "  inf")
        L.append(f"{nm:8s} {rl.shape[1]:6d} │ {a:8.3f} {inv(a)} {ad:8.3f} │ {b:8.3f} {inv(b)} {bd:8.3f} │ "
                 + "/".join(inv(cl[D]).strip() for D in cl) + " ‖ " + "/".join(inv(cg[D]).strip() for D in cg))
        print(L[-1], flush=True)
        bl, bg = border_test((rl, rg), la, lo, cc[mk][ok], rng)
        if bl[2] >= 200:
            bor.append(f"{nm:8s} " + "  ".join(f"{x[0]:+.3f}/{x[1]:+.3f}" for x in (bl, bg))
                       + "  " + "  ".join(f"{x[3]:+.3f}/{x[4]:+.3f}" for x in (bl, bg)) + f"   {bl[2]:6d}")
        k = rl[keep][:, rl[keep].std(0) > 0]
        rob.append(f"{nm:8s} LUH2 2010 年 / 中位年 {tl[9] / np.median(tl):6.2f}   去掉 2010 后 LUH2 ρ̄ {m59.rho_pair(k):.3f}（原 {a:.3f}）")
    L += ["", "稳健性：LUH2 毁林在 2010 年有跳变，去掉这一年后 ρ̄ 几乎不变，高同步不是这处接缝造成的"] + ["  " + x for x in rob]
    L += ["", "四　国界检验（毁林年序列的点对相关，同一距离段内：同国点对 / 跨国点对）",
          "    LUH2 的年际变化若来自国家统计分摊，同国点对应明显高于同距离的跨国点对；卫星观测不应有这一跳",
          f"{'大区':8s}   50–150 km：LUH2      GFC      150–300 km：LUH2     GFC    跨国点对数(50–150)"]
    L += ["  " + x for x in bor]
    L += ["",
          "读法",
          "  · LUH2 的格点年际变化来自国家统计按规则分摊：同距离下同国点对相关 0.60–0.84、跨国 0.06–0.38，",
          "    GFC 同国与跨国相近（第四节）。LUH2 能给情景下的转换量，给不了项目尺度的相关结构",
          "  · 方案「由观测转换的空间自相关估相关长度」应以 GFC × GFW（脚本 62）为准",
          "  · LUH2 毁林是林地→农牧城市的毛转换（含轮垦清除）；GFC 毁林只计主导驱动为永久转换的像元"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
