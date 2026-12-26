"""76 - land-use-change risk (Sec. 4.1): the forest-conversion hazard under the LUH2 SSP scenarios, with the correlation length estimated from observed deforestation (GFC x GFW) on the latent scale.

Data: LUH2 v2f future transitions (Hurtt 2020, the SSPs of Riahi 2017), 0.25 deg, 2015 to 2100, IMAGE SSP1-2.6, MESSAGE SSP2-4.5, MAGPIE SSP5-8.5; the t-th transition is t to t+1, recorded as t+1 (as 68); start is the 2015 forest of the historical states.nc (primf + secdf); reference GFC x GFW deforestation (driver 1 + 2 + 6) and shifting (3), script 62, 2001-2022.

Definitions: conversion forest to cropland/pasture/rangeland/urban (as 68); harvest not counted (forest stays forest, GFC logging); forest-to-secondary-non-forest (secdn) separate. Forest area updated yearly: f(t+1) = f(t) - forest-out (including to secdn) + non-forest to secdf (fallow, afforestation). Hazard h_i(t) = conversion / current forest; cumulative probability P = 1 - Pi(1 - h) over 2015-2100. Cells: GFC 2000 canopy > 10%, LUH2 land, LUH2 2015 forest (as 68 plus the last). Calibration: 68 showed LUH2 historical deforestation (2001-2014) is 2.6x GFC, so two versions: A raw LUH2; B per-region k = GFC (deforestation + shifting) / LUH2 historical deforestation; LUH2 deforestation is gross (includes shifting clearing), so B's reference is deforestation + shifting, with the deforestation-only k also listed.

Content: (1) calibration and the 2016-2022 out-of-sample check (LUH2 SSP early years vs GFC 2016-2022); (2) conversion area and hazard over time and cumulative probability per scenario and region (A / B); (3) the observed-deforestation latent-scale correlation (event = annual deforestation >= 1% of canopy, tetrachoric + bias correction + two-scale fit) and floor. LUH2's own spatial correlation is not used (68's country-border check shows it comes from national-statistics downscaling).
Output: out/summary_76.txt, out/wu/luh2_ssp_hazard.npz, out/wu/deforest_latent_two_scale.csv"""
import os
import importlib.util as ilu
import numpy as np
import pandas as pd
import netCDF4 as nc
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m67 = _load("m67", "67_latent_two_scale.py")
m68 = _load("m68", "68_luh2_vs_gfc.py")
m74 = _load("m74", "74_fire_gfed5.py")
LUH = "../luh2"
SCEN = {"SSP1-2.6": "transitions_IMAGE-ssp126.nc", "SSP2-4.5": "transitions_MESSAGE-ssp245.nc",
        "SSP5-8.5": "transitions_MAGPIE-ssp585.nc"}
FOREST, TARGET = m68.FOREST, m68.TARGET
NONFOREST = ("primn", "secdn", "urban", "c3ann", "c4ann", "c3per", "c4per", "c3nfx", "pastr", "range")
SUMMARY = "out/summary_76.txt"
NPZ = "out/wu/luh2_ssp_hazard.npz"
TABLE = "out/wu/deforest_latent_two_scale.csv"
REGIONS = tuple(m59.CONTINENTS)
YEARS = np.arange(2016, 2101)                   # 85 transitions, recorded by end year
PERIODS = ((2016, 2030), (2031, 2050), (2051, 2100))
THR = 0.01


def base():
    """Cells, areas, forest-cell mask, 2015 LUH2 forest, and 68's historical LUH2 and GFC (2001-2014)."""
    lu, gf = m68.read_luh2(), m68.read_gfc()
    A = lu["carea"].astype("float64")
    s = nc.Dataset(f"{LUH}/states.nc")
    f2015 = sum(np.ma.filled(s[v][2015 - 850], 0.0).astype("float64") for v in FOREST)
    mask = (np.nan_to_num(gf["tc2000"]) > 10) & lu["land"] & (f2015 > 1e-6)
    lat = 89.875 - 0.25 * np.arange(720)
    lon = -179.875 + 0.25 * np.arange(1440)
    la2 = np.repeat(lat[:, None], 1440, 1)
    lo2 = np.repeat(lon[None, :], 720, 0)
    g = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc").sel(year=slice(2016, 2022))
    gfc_late = {k: np.nan_to_num(m74.to025(g[f"loss_{k}"].values)) for k in ("deforest", "shifting")}
    return dict(A=A, f2015=f2015, mask=mask, la2=la2, lo2=lo2, lu=lu, gf=gf, gfc_late=gfc_late,
                tc=np.nan_to_num(gf["tc2000"]))


def read_ssp(path, flat):
    """Return (85, n) forest-to-target conversion, forest-to-secdn, non-forest-to-secdf, all cell area fractions."""
    d = nc.Dataset(path)
    get = lambda v: np.ma.filled(d[v][:], 0.0).astype("float32").reshape(len(YEARS), -1)[:, flat]
    conv = sum(get(f"{a}_to_{b}") for a in FOREST for b in TARGET)
    secdn = sum(get(f"{a}_to_secdn") for a in FOREST)
    inflow = sum(get(f"{b}_to_secdf") for b in NONFOREST)
    return conv.astype("float64"), secdn.astype("float64"), inflow.astype("float64")


def propagate(f0, conv, secdn, inflow):
    """Yearly forest area and hazard; return h (85, n), year-start forest f (85, n)."""
    T, n = conv.shape
    h, F = np.zeros((T, n)), np.zeros((T, n))
    f = f0.copy()
    for t in range(T):
        F[t] = f
        with np.errstate(all="ignore"):
            h[t] = np.where(f > 1e-9, np.minimum(conv[t] / f, 1.0), 0.0)
        f = np.maximum(f - conv[t] - secdn[t] + inflow[t], 0.0)
    return h, F


def cum_prob(h):
    return 1.0 - np.prod(1.0 - h, axis=0)


def main():
    rng = np.random.default_rng(76)
    B = base()
    A, mask, la2, lo2, lu, gf = B["A"], B["mask"], B["la2"], B["lo2"], B["lu"], B["gf"]
    flat = np.flatnonzero(mask.ravel())
    Af, f0 = A.ravel()[flat], B["f2015"].ravel()[flat]
    reg = {cn: f(lo2, la2).ravel()[flat] for cn, f in m59.CONTINENTS.items()}
    reg_all = {"全球": np.ones(len(flat), bool), **reg}
    tot = lambda a, mk: (a[:, mk] * Af[mk]).sum(1)                   # km2/yr
    L = ["=" * 78, "76 — 土地利用变化风险：LUH2 SSP 情景下林地转换的危险率（0.25°，2016–2100）", "=" * 78,
         f"林地格点（GFC 2000 树冠 > 10%、LUH2 陆地、2015 年 LUH2 有林）{len(flat)} 个；"
         f"2015 年 LUH2 林地 {(f0 * Af).sum() / 1e6:.2f} Mkm²", ""]

    # calibration (2001-2014, the same cells)
    hist = {k: gf[k].reshape(14, -1)[:, flat] for k in ("deforest", "shifting")}
    lh = lu["deforest"].reshape(14, -1)[:, flat].astype("float64")
    late = {k: B["gfc_late"][k].reshape(7, -1)[:, flat] for k in ("deforest", "shifting")}
    k_ds, k_d = {}, {}
    for cn, mk in reg_all.items():
        l = tot(lh, mk).mean()
        k_ds[cn] = (tot(np.nan_to_num(hist["deforest"]) + np.nan_to_num(hist["shifting"]), mk).mean()) / l
        k_d[cn] = tot(np.nan_to_num(hist["deforest"]), mk).mean() / l
    kmap = np.full(len(flat), k_ds["全球"])                 # cells outside any region box use the global coefficient
    for cn, mk in reg.items():
        kmap[mk] = k_ds[cn]

    ssp = {}
    for nm, fn in SCEN.items():
        conv, secdn, inflow = read_ssp(f"{LUH}/{fn}", flat)
        h, F = propagate(f0, conv, secdn, inflow)
        hc = np.minimum(h * kmap[None], 1.0)
        ssp[nm] = dict(conv=conv, secdn=secdn, inflow=inflow, h=h, F=F, P=cum_prob(h), Pc=cum_prob(hc))
        print(f"  {nm}：林地转换 2016–2100 合计 {(conv * Af).sum() / 1e6:.2f} Mkm²，→secdn {(secdn * Af).sum() / 1e6:.3f}，"
              f"非林地→secdf {(inflow * Af).sum() / 1e6:.2f}", flush=True)


    # 1. calibration and out-of-sample check
    from scipy.stats import spearmanr
    i7 = (YEARS >= 2016) & (YEARS <= 2022)
    L += ["一　标定系数 k 与 2016–2022 样本外检验（千 km²/年；同一批林地格点）",
          "    k = GFC / LUH2 历史毁林（2001–2014）；2016–2022 栏为 GFC 毁林 / 毁林 + 轮垦，与三个情景的 LUH2 头 7 年对照",
          "    空间 r = 各格点 2016–2022 年均值的相关（SSP2-4.5 vs GFC 毁林 + 轮垦，Pearson / Spearman）",
          f"{'大区':8s} {'k(毁林+轮垦)':>12s} {'k(毁林)':>8s} │ {'LUH2史':>7s} {'GFC史':>7s} │ {'GFC毁林':>7s} {'+轮垦':>6s} │"
          f" {'SSP1-2.6':>8s} {'SSP2-4.5':>8s} {'SSP5-8.5':>8s} │ 空间 r"]
    for cn, mk in reg_all.items():
        gd = tot(late["deforest"], mk).mean()
        gds = tot(late["deforest"] + late["shifting"], mk).mean()
        ls = [tot(ssp[nm]["conv"][i7], mk).mean() for nm in SCEN]
        a = ssp["SSP2-4.5"]["conv"][i7][:, mk].mean(0)
        b = (late["deforest"] + late["shifting"])[:, mk].mean(0)
        L.append(f"{cn:8s} {k_ds[cn]:12.2f} {k_d[cn]:8.2f} │ {tot(lh, mk).mean() / 1e3:7.1f} "
                 f"{tot(np.nan_to_num(hist['deforest']) + np.nan_to_num(hist['shifting']), mk).mean() / 1e3:7.1f} │"
                 f" {gd / 1e3:7.1f} {gds / 1e3:6.1f} │ " + " ".join(f"{x / 1e3:8.1f}" for x in ls)
                 + f" │ {np.corrcoef(a, b)[0, 1]:+.2f} / {spearmanr(a, b)[0]:+.2f}")
    L.append("")

    # 2. scenario hazard
    pw = f0 * Af
    L += ["二　各情景的林地转换（千 km²/年）、危险率（%/年 = 转换 / 当年林地）与 2015–2100 累计转换概率",
          "    P 为格点累计概率按 2015 年林地面积加权；A 原始，B 乘标定系数 k(毁林+轮垦)；P>50% 为这类格点占 2015 年林地的比例（A）"]
    hdr = (f"{'大区':8s} │ " + " ".join(f"{f'{a}–{b % 100:02d}':>8s}" for a, b in PERIODS) + " │ "
           + " ".join(f"{f'h {a}–{b % 100:02d}':>10s}" for a, b in PERIODS) + f" │ {'P(A)':>6s} {'P(B)':>6s} {'P>50%':>6s}")
    for nm in SCEN:
        S = ssp[nm]
        L += [f"  {nm}", "  " + hdr]
        for cn, mk in reg_all.items():
            conv_p, h_p = [], []
            for a, b in PERIODS:
                ip = (YEARS >= a) & (YEARS <= b)
                c = tot(S["conv"][ip], mk)
                fa = tot(S["F"][ip], mk)
                conv_p.append(c.mean())
                h_p.append((c / fa).mean())
            w = pw[mk]
            pa, pb = (S["P"][mk] * w).sum() / w.sum(), (S["Pc"][mk] * w).sum() / w.sum()
            big = w[S["P"][mk] > 0.5].sum() / w.sum()
            L.append(f"  {cn:8s} │ " + " ".join(f"{x / 1e3:8.1f}" for x in conv_p) + " │ "
                     + " ".join(f"{x * 100:10.3f}" for x in h_p) + f" │ {pa:6.1%} {pb:6.1%} {big:6.1%}")
        print("\n".join(L[-len(reg_all) - 2:]), flush=True)
    L.append("")

    out = {}
    for nm, S in ssp.items():
        tag = nm.replace("-", "").replace(".", "")
        for key, arr in (("P_raw", S["P"]), ("P_cal", S["Pc"])):
            g = np.full(720 * 1440, np.nan, "float32")
            g[flat] = arr
            out[f"{tag}_{key}"] = g.reshape(720, 1440)
        for a, b in PERIODS:
            ip = (YEARS >= a) & (YEARS <= b)
            g = np.full(720 * 1440, np.nan, "float32")
            g[flat] = S["h"][ip].mean(0)
            out[f"{tag}_h_{a}_{b}"] = g.reshape(720, 1440)
    g = np.full(720 * 1440, np.nan, "float32")
    g[flat] = kmap
    np.savez_compressed(NPZ, k_map=g.reshape(720, 1440), **out)
    del ssp


    # 3. observed-deforestation latent-scale correlation
    tcv = B["tc"]
    canopy = A * tcv / 100.0
    fm = (tcv > 10) & lu["land"]
    gall = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc").sel(year=slice(2001, 2022))
    gd = np.nan_to_num(m74.to025(gall.loss_deforest.values))
    with np.errstate(all="ignore"):
        rate = np.where(fm[None], np.minimum(gd * A[None] / np.maximum(canopy, 1e-9)[None], 1.0), 0.0)
    T = rate.shape[0]
    L += ["三　观测毁林（GFC × GFW 驱动 1 + 2 + 6，2001–2022）的潜在尺度相关",
          "  1 阈值扫描（同一批格点：≥ 5% 阈值下至少一年有事件、≥ 0.1% 下并非每年都有）",
          f"  {'大区':8s} {'阈值':>6s} {'格点':>6s} {'p中位':>6s}  {'ρL@30':>6s} {'@100':>6s} {'@500':>6s} {'@2000':>6s}"]
    for cn in REGIONS:
        mk = m59.CONTINENTS[cn](lo2, la2) & fm
        r = rate[:, mk]
        bs = ((r > 0.05).mean(0) > 0) & ((r > 0.001).mean(0) < 1)
        if bs.sum() < 300:
            L.append(f"  {cn:8s} 格点太少（{int(bs.sum())}）")
            continue
        r, la, lo = r[:, bs], la2[mk][bs], lo2[mk][bs]
        for thr in (0.001, 0.01, 0.05):
            E = (r > thr).astype(float)
            lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
            L.append(f"  {cn:8s} {thr:6.3f} {r.shape[1]:6d} {np.median(E.mean(0)):6.3f}  {m74.at(lg, rl, 30):6.3f}"
                     f" {m74.at(lg, rl, 100):6.3f} {m74.at(lg, rl, 500):6.3f} {m74.at(lg, rl, 2000):6.3f}")
        print(L[-1], flush=True)
    L += ["", f"  2 主口径（阈值 {THR:.0%}）：偏差校正后的两尺度拟合；地板 = 拟合函数在足迹上的平均；对照为观测尺度 ρ̄（脚本 62 的口径）",
          f"  {'大区':8s} {'格点':>6s} {'p中位':>6s}  {'a1':>6s} {'ℓ1':>6s} {'a2':>6s} {'ℓ2':>7s} {'块金':>5s} {'ΔAIC':>6s}"
          f"  {'观测ρ̄':>7s}  地板 1/ρ̄L @100/500/2000 km"]
    rows = []
    for cn in REGIONS:
        mk = m59.CONTINENTS[cn](lo2, la2) & fm
        r = rate[:, mk]
        E, ok = m74.events(r, THR)
        if ok.sum() < 300:
            L.append(f"  {cn:8s} 有事件的格点太少（{int(ok.sum())}）")
            continue
        E, la, lo, rr = E[:, ok], la2[mk][ok], lo2[mk][ok], r[:, ok]
        p = E.mean(0)
        lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
        f0_, _ = m67.fit_ts(lg, rl, se)
        blg, bias = m67.sim_bias(f0_, la, lo, p, T, rng)
        f1, daic = m67.fit_ts(lg, rl - np.interp(np.log(lg), np.log(blg), bias), se)
        fl = m74.floor_fit(f1, la, lo, rng)
        ro = m59.rho_pair(rr[:, rr.std(0) > 0])
        rows.append(dict(continent=cn, M=E.shape[1], p_med=float(np.median(p)), **f1, nugget=1 - f1["a1"] - f1["a2"],
                         dAIC=daic, rho_obs=ro, **{f"floorL_{D}": 1 / v for D, v in fl.items()}))
        L.append(f"  {cn:8s} {E.shape[1]:6d} {np.median(p):6.3f}  {f1['a1']:6.3f} {f1['l1']:6.1f} {f1['a2']:6.3f} {f1['l2']:7.0f}"
                 f" {(1 - f1['a1'] - f1['a2']) * 100:4.0f}% {daic:6.1f}  {ro:7.3f}  " + "/".join(m74.inv(v) for v in fl.values()))
        print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")
    L += ["",
          "读法",
          "  · 危险率 h 与累计概率 P 是格点（约 28 km）尺度：格点内被转换的林地比例，不区分项目是否在被转换的那部分",
          "  · B 版假定 LUH2 相对 GFC 的高估在情景期与 2001–2014 相同；一节的 2016–2022 检验可看这一假定是否成立",
          "  · 三节的事件是毁林，组合模型里与其他灾种的相关作为结构参数处理（方案 §4.2），这里只估同灾种的相关"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
