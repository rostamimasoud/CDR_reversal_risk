"""61 - recompute the diversification floor of Europe (EFDA), Australia and the conterminous US with the pairwise correlation rho_bar.

Why (the finding of script 59): the project's M_eff (proposition effective-exact, equal weights and loss) is the Rayleigh quotient of the pairwise correlation, M_eff = M^2 / sum_mn rho_mn = 1 / (1/M + (1 - 1/M) rho_bar), with rho_bar the mean off-diagonal correlation and M -> infinity floor 1/rho_bar. Scripts 17/47/48 and the common-shock definition use the variance-weighted rho_c = var_year / var_cell, i.e. rho_c = sum_{m!=n} cov_mn / (M sum v_m) ~ rho_bar h, h = ((sum sigma)^2 / sum sigma^2 - 1)/(M - 1) <= 1; with uneven cell variance h < 1 and 1/rho_c overestimates the floor. This script reproduces rho_c on the original data and definition, then computes rho_bar, h and M_eff on the same cells to see how much the Sec. 3.6 numbers change.

Data and definitions (all copied from the original scripts, which are left unchanged): Europe EFDA factor 1 (windthrow/beetle), 1985-2023, cell forest fraction >= 0.2, 1 km and 16.5 km (= script 17, the source of the cited 0.149 / 0.120 / 0.036); Australia Bushfire, fire years 1990-2024, 16 km, cells burned at least once (= 47); US CarbonPlan fire_terraclimate annual probability, 16 km, 1984-2018, full domain and California (= 17)."""
import os
import gc
import importlib.util as ilu
import numpy as np
import rasterio


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m17 = _load("m17", "17_two_region.py")
m59 = _load("m59", "59_global_correlation.py")
SUMMARY = "out/summary_61.txt"
COUNTRIES = ["czechia", "austria", "slovakia"]
SCALES = [33, 550]                      # × 30 m = 0.99 km / 16.5 km
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def efda_rates(country, scales=SCALES):
    """The strip aggregation of 17.efda_all_scales, but returning the yearly per-cell disturbance rate instead of statistics."""
    ag = f"{m17.EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{m17.EX}/{country}/forest_mask_{country}.tif"
    with rasterio.open(fm) as ds:
        H, W = ds.height, ds.width
        fblk = {k: np.zeros((H // k, W // k), dtype=np.int64) for k in scales}
        for r0 in range(0, (H // m17.STRIP) * m17.STRIP, m17.STRIP):
            st = ds.read(1, window=rasterio.windows.Window(0, r0, W, m17.STRIP))
            m17._accum_strip(fblk, None, (st == 1), r0, scales)
            del st
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = {k: np.full((nb,) + fblk[k].shape, np.nan, dtype=np.float32) for k in scales}
        for bi in range(1, nb + 1):
            hacc = {k: np.zeros_like(fblk[k]) for k in scales}
            for r0 in range(0, (H // m17.STRIP) * m17.STRIP, m17.STRIP):
                st = ds.read(bi, window=rasterio.windows.Window(0, r0, W, m17.STRIP))
                m17._accum_strip(hacc, None, (st == m17.AGENT), r0, scales)
                del st
            for k in scales:
                need = m17.MIN_FRAC * k * k
                with np.errstate(invalid="ignore", divide="ignore"):
                    rates[k][bi - 1] = np.where(fblk[k] >= need, hacc[k] / np.maximum(fblk[k], 1), np.nan)
            del hacc
            gc.collect()
    return rates


def stats(rates, keep_extra=None):
    """rates (T, ny, nx); remove only the cell time mean. Return the original-definition rho_c (finite-sample term kept, as 17/47),
    rho_bar (pairwise mean, finite-sample term removed), h and the Rayleigh quotient at the actual M."""
    T = rates.shape[0]
    ok = np.isfinite(rates).all(axis=0)
    if keep_extra is not None:
        ok &= keep_extra
    R = rates[:, ok].astype(np.float64)
    R = R - R.mean(0, keepdims=True)
    # reproduce the original definition: 17's rho_c_from_rates keeps all finite cells (including never-disturbed zero-variance cells)
    rho_c_all = float(np.var(R.mean(axis=1), ddof=1) / (np.mean(np.var(R, axis=0, ddof=0)) * T / (T - 1)))
    M_all = R.shape[1]
    sd = R.std(0, ddof=1)
    R, sd = R[:, sd > 0], sd[sd > 0]          # the correlation is only defined on disturbed cells (as 47, 59)
    M = R.shape[1]
    var_cell = float(np.mean(sd ** 2))
    var_year = float(np.var(R.mean(axis=1), ddof=1))
    rho_c = var_year / var_cell
    rho_bar = m59.rho_pair(R)
    h = ((sd.sum() ** 2 / (sd ** 2).sum()) - 1) / (M - 1)
    meff_M = 1.0 / (1.0 / M + (1 - 1.0 / M) * rho_bar)
    top5 = np.sort(sd ** 2)[::-1][:max(1, M // 20)].sum() / (sd ** 2).sum()
    return dict(M_all=M_all, rho_c_all=rho_c_all, M=M, T=T, rho_c=rho_c, inv_c=1 / rho_c,
                rho_bar=rho_bar, inv_bar=1 / rho_bar if rho_bar > 0 else np.inf, h=h,
                meff_M=meff_M, top5=top5)


def line(name, scale, s, ref=None):
    r = f"（原文 {ref}）" if ref else ""
    say(f"{name:<12}{scale:>7}  全格 M={s['M_all']:>6,} ρc={s['rho_c_all']:.4f}{r}")
    say(f"{'':<12}{'':>7}  有扰动格 M={s['M']:>6,}  ρc={s['rho_c']:.4f} → 1/ρc {s['inv_c']:6.1f}   "
        f"ρ̄={s['rho_bar']:.4f} → 1/ρ̄ {s['inv_bar']:6.1f}   h={s['h']:.3f}   "
        f"按实际 M 的 M_eff {s['meff_M']:6.1f}   前 5% 格占方差 {s['top5']:.0%}")


def main():
    rows = []
    say("=" * 78)
    say("61 — 用两两相关 ρ̄ 重算分散化地板（原数据、原口径；不改原脚本）")
    say("=" * 78)
    say()
    say("欧洲 EFDA 风倒/甲虫，1985–2023（脚本 17 口径）")
    ref17 = {("czechia", 550): "0.1469", ("austria", 550): "0.1195", ("slovakia", 550): "0.0360",
             ("czechia", 33): "0.0318", ("austria", 33): "0.0170", ("slovakia", 33): "0.0072"}
    for c in COUNTRIES:
        rates = efda_rates(c)
        for k in SCALES:
            s = stats(rates[k])
            line(c, f"{k * 30 / 1000:.1f}km", s, ref17.get((c, k)))
            rows.append((f"欧洲 {c}", f"{k * 30 / 1000:.1f} km", s))
        del rates
        gc.collect()
    say()
    say("澳洲 Bushfire，火年 1990–2024，16 km（脚本 47 口径，缓存 au_frac_bushfire_all.npz）")
    z = np.load("out/au_frac_bushfire_all.npz")
    frac = z["frac"].astype(np.float64)
    burned = (frac > 0).sum(0) >= 1
    s = stats(frac, burned)
    line("澳洲", "16km", s, "0.0324")
    rows.append(("澳洲 Bushfire", "16 km", s))
    say()
    say("美国 CarbonPlan fire_terraclimate，16 km，1984–2018（脚本 17 口径；模型输出）")
    for reg, ref in ((None, "0.2114"), ("CA", "0.4860")):
        a = m17.fire_us_annual(reg)
        s = stats(a)
        line("美国全域" if reg is None else "加州", "16km", s, ref)
        rows.append(("美国 " + ("全域" if reg is None else "加州"), "16 km", s))
    say()
    say("-" * 78)
    say("汇总（项目尺度 16 km 左右）")
    say("-" * 78)
    say(f"{'区域':<16}{'尺度':>8}{'1/ρc（原）':>11}{'1/ρ̄（正）':>11}{'h':>7}{'M_eff(实际M)':>14}")
    for name, sc, s in rows:
        say(f"{name:<16}{sc:>8}{s['inv_c']:>11.1f}{s['inv_bar']:>11.1f}{s['h']:>7.3f}{s['meff_M']:>14.1f}")
    say()
    say("读法")
    say("  · 1/ρ̄ 才是方案 Rayleigh 商在 M → ∞ 的地板；1/ρc 比它高 ρ̄/ρc 倍。ρc ≈ ρ̄·h 只在相关与格点方差无关时成立；高方差格相关更强时，差距小于 1/h")
    say("  · 「全格 ρc」与原文一致说明复现无误；「有扰动格」去掉了从未扰动的零方差格")
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
