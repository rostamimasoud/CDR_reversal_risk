"""17 - two-region comparison: conterminous US vs Europe, rho_c and Meff under the same method.

Why: the Wu et al. global reversal-risk atlas is not yet public (preprint: to be published on acceptance), so the global parameters are unavailable; two independent regions are compared instead, and the between-region difference itself is evidence that rho_c is not a universal constant.

Comparability: the two datasets differ (EFDA satellite observations, 30 m, 1985-2023, binary events; fire_terraclim model output, 16 km, 1984-2018, monthly probability). The time spans nearly overlap and are comparable, but the spatial scale differs by 500x and rho_c depends on aggregation scale, so EFDA is recomputed at 990 m / 3.3 km / 9.9 km / 16.5 km to compare at 16 km.

Caveat to keep: EFDA is observed, the fire field is model output; the model's spatial smoothing raises rho_c (larger common-signal share), so the US side is expected to be biased high and the difference cannot all be attributed to the region."""
import os, numpy as np, rasterio, zarr

EX = "../extracted"
BASE = "../anderegg/forest-risks-archive-v1.0"
OUT = "out"
os.makedirs(OUT, exist_ok=True)

AGENT = 1                       # windthrow / beetle
MIN_FRAC = 0.2                  # minimum forest-pixel fraction within a cell
SCALES = [33, 110, 330, 550]    # x30 m = 990 m / 3.3 km / 9.9 km / 16.5 km
CA = dict(lat=(32.5, 42.0), lon=(-124.5, -114.0))


def block_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    if ny2 == 0 or nx2 == 0:
        return None
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def rho_c_from_rates(rates):
    """rates: (nT, ny, nx) annual rates, NaN allowed.
    Remove only the per-cell time mean (keeping the common year effect); return rho_c, Meff and the variance decomposition."""
    blk_mean = np.nanmean(rates, axis=0)
    res = rates - blk_mean[None, :, :]
    ok = np.isfinite(res).all(axis=0)
    M = int(ok.sum())
    if M < 50:
        return None
    R = res[:, ok]
    nT = R.shape[0]
    dof = nT / (nT - 1.0)
    var_cell = float(np.mean(np.var(R, axis=0, ddof=0)) * dof)
    year_mean = R.mean(axis=1)
    var_year = float(np.var(year_mean, ddof=1))
    if var_cell <= 0:
        return None
    rho_c = var_year / var_cell
    meff = var_cell / var_year if var_year > 0 else np.inf
    return dict(M=M, nT=nT, var_cell=var_cell, var_year=var_year,
                rho_c=rho_c, meff=meff)


STRIP = 1650        # a common multiple of 33/110/330/550, the strip height; one strip about 54 MB


def _accum_strip(acc, fblk, hit_strip, r0, scales):
    """Aggregate one row strip into the block counts of each scale. r0 is the strip start row (a multiple of each k)."""
    for k in scales:
        if k not in acc:
            continue
        hb = block_sum(hit_strip.astype(np.int32), k)
        if hb is None:
            continue
        br0 = r0 // k
        acc[k][br0:br0 + hb.shape[0], :hb.shape[1]] += hb


def efda_all_scales(country, scales=SCALES):
    """Read by row strips to avoid loading a whole band (the Czech single band int32 is about 753 MB,
    and an astype copy briefly exceeds 1.5 GB, which killed two earlier versions).
    A strip height of 1650 rows is a common multiple of all block sizes, so block edges never cross strips."""
    import gc
    ag = f"{EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{EX}/{country}/forest_mask_{country}.tif"
    if not (os.path.exists(ag) and os.path.exists(fm)):
        return {}

    with rasterio.open(fm) as ds:
        H, W = ds.height, ds.width
        fblk = {}
        for k in scales:
            ny, nx = H // k, W // k
            if ny > 0 and nx > 0:
                fblk[k] = np.zeros((ny, nx), dtype=np.int64)
        for r0 in range(0, (H // STRIP) * STRIP, STRIP):
            strip = ds.read(1, window=rasterio.windows.Window(0, r0, W, STRIP))
            _accum_strip(fblk, None, (strip == 1), r0, [k for k in fblk])
            del strip
        gc.collect()

    out = {}
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = {k: np.full((nb,) + fblk[k].shape, np.nan, dtype=np.float32)
                 for k in fblk}
        for bi in range(1, nb + 1):
            hacc = {k: np.zeros_like(fblk[k]) for k in fblk}
            for r0 in range(0, (H // STRIP) * STRIP, STRIP):
                strip = ds.read(bi, window=rasterio.windows.Window(0, r0, W, STRIP))
                _accum_strip(hacc, None, (strip == AGENT), r0, [k for k in fblk])
                del strip
            for k in fblk:
                need = MIN_FRAC * k * k
                with np.errstate(invalid="ignore", divide="ignore"):
                    rates[k][bi - 1] = np.where(fblk[k] >= need,
                                                hacc[k] / np.maximum(fblk[k], 1), np.nan)
            del hacc
            gc.collect()

    for k in list(fblk):
        r = rho_c_from_rates(rates[k].astype(np.float64))
        if r:
            out[k * 30 / 1000.0] = r
        rates[k] = None
        gc.collect()
    return out


def fire_us_annual(region=None):
    """fire_terraclimate monthly probability -> annual probability (35, 195, 302). region='CA' clips to California."""
    z = zarr.open(f"{BASE}/fire_terraclimate.zarr/fire_terraclimate.zarr", mode="r")
    h = z["historical"]
    nT = h.shape[0] // 12
    out = np.full((nT,) + h.shape[1:], np.nan)
    for y in range(nT):
        blk = h[y*12:(y+1)*12, :, :]
        with np.errstate(invalid="ignore"):
            out[y] = np.nanmean(blk, axis=0) * 12.0
    if region == "CA":
        lat = z["lat"][:]; lon = z["lon"][:]
        m = ((lat >= CA["lat"][0]) & (lat <= CA["lat"][1]) &
             (lon >= CA["lon"][0]) & (lon <= CA["lon"][1]))
        out = np.where(m[None, :, :], out, np.nan)
    return out


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("17 — 两区域对照：欧洲（EFDA 观测）vs 美国本土（火灾模型场）")
    say("=" * 78)
    say()
    say("全球图集未公开（预印本：论文接受后发布），故用两独立区域对照。")
    say("两侧时间跨度几乎重叠：EFDA 1985-2023（39 年），火灾 1984-2018（35 年）。")
    say()

    # ---- Europe: multi-scale ----
    say("-" * 78)
    say("欧洲（EFDA，因子 1 = windthrow / beetle），rho_c 随聚合尺度的变化")
    say("-" * 78)
    say()
    say(f"{'国家':<12}{'尺度':>10}{'有效格':>10}{'rho_c':>10}{'Meff':>9}")
    say("-" * 52)
    eu = {}
    for c in ("czechia", "austria", "slovakia"):
        eu[c] = efda_all_scales(c)
        for km in sorted(eu[c]):
            r = eu[c][km]
            say(f"{c:<12}{km:>8.1f}km{r['M']:>10,}{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
        say()

    # ---- US: 16 km ----
    say("-" * 78)
    say("美国本土（fire_terraclimate，16 km，1984-2018）")
    say("-" * 78)
    say()
    us = {}
    for lab, reg in (("CONUS 全域", None), ("加州", "CA")):
        ann = fire_us_annual(reg)
        r = rho_c_from_rates(ann)
        if r:
            us[lab] = r
            say(f"  {lab:<12} 有效格 {r['M']:>7,}  年数 {r['nT']}  "
                f"rho_c {r['rho_c']:.4f}  Meff {r['meff']:.1f}")
    say()

    # ---- same-scale comparison ----
    say("=" * 78)
    say("同尺度对照（16 km 左右）")
    say("=" * 78)
    say()
    say(f"{'区域':<22}{'数据性质':<14}{'尺度':>9}{'rho_c':>10}{'Meff':>9}")
    say("-" * 66)
    for c in eu:
        if 16.5 in eu[c]:
            r = eu[c][16.5]
            say(f"{'欧洲 '+c:<22}{'卫星观测':<14}{'16.5km':>9}"
                f"{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
    for lab, r in us.items():
        say(f"{'美国 '+lab:<22}{'模型输出':<14}{'16km':>9}"
            f"{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
    say()

    # ---- scale dependence ----
    say("-" * 78)
    say("rho_c 的尺度依赖性（欧洲三国）")
    say("-" * 78)
    say()
    for c in eu:
        ks = sorted(eu[c])
        if len(ks) >= 2:
            lo, hi = eu[c][ks[0]], eu[c][ks[-1]]
            say(f"  {c:<12} {ks[0]:.1f}km: rho_c={lo['rho_c']:.4f}  ->  "
                f"{ks[-1]:.1f}km: rho_c={hi['rho_c']:.4f}   "
                f"比 {hi['rho_c']/lo['rho_c']:.1f} 倍")
    say()
    say("  rho_c 随聚合尺度上升是预期的：聚合平均掉格点内的独立噪声，")
    say("  共同年效应的相对份额因而上升。所以引用 rho_c 必须标明尺度，")
    say("  且项目尺度应与估计尺度一致——这一点要写进文档。")
    say()

    say("=" * 78)
    say("限定")
    say("=" * 78)
    say("1. 两侧数据性质不同：EFDA 是卫星观测的离散事件，火灾场是模型输出")
    say("   的连续概率。模型的空间平滑会抬高 rho_c，故美国侧预期偏高，")
    say("   区域差异不能全部归因于地理。")
    say("2. 灾种不同：欧洲用windthrow / beetle（中欧主导），美国用火灾。中欧火灾")
    say("   像元占比 0.00%，无法用同一灾种对照。")
    say("3. 这是两点对照，不是全球估计。rho_c 的区域离散（见上表）本身")
    say("   即是「不可当普适常数」的证据，这是本对照的主要结论。")

    with open(f"{OUT}/summary_17.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_17.txt")


if __name__ == "__main__":
    main()
