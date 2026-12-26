"""87 - the climate response of non-fire natural disturbance (drought mortality, insects, wind): the change in the CMIP6 soil-water drought frequency as the multiplier, checked against the Seidl et al. 2020 process model (temperate/boreal, end of century SSP2-4.5).

Basis: the GFC x GFW "other natural disturbance" class is mostly drought mortality and insects (and windthrow); drought mortality follows the soil-water drought frequency directly, and the temperate/boreal bark-beetle outbreaks are triggered by drought stress, so both rise with drought frequency. There is no per-cause process-model projection at global scale (the ISIMIP3b biome sector has no mortality output), so the drought-frequency change is taken as the common multiplier for both, with Seidl 2020 (a process model with fire, wind and beetle) used to check the magnitude.

Data: 78's 14 CMIP6 models surface soil water, f10 = the fraction of months below the baseline (1985-2014) 10th percentile (baseline 0.10); multiplier = f10 / 0.10; sigma = the between-model standard deviation of the log multiplier. Seidl 2020: S20dist_final (%) of the Anderegg 2022 package, 1 deg.
Output: out/summary_87.txt; out/wu/drought_disturbance_multiplier.npz (1 deg, model median and log standard deviation)"""
import os
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_87.txt"
NPZ = "out/wu/drought_disturbance_multiplier.npz"


def main():
    m59 = _load("m59", "59_global_correlation.py")
    m78 = _load("m78", "78_cmip6_spei.py")
    m85 = _load("m85", "85_anderegg2022_check.py")
    S = [np.load(f"{m78.DIR}/{f}") for f in sorted(os.listdir(m78.DIR)) if f.startswith("sm_")]
    f10 = np.stack([z["f10"] for z in S])                       # (model, scenario, period, 180, 360), latitude south to north
    lat, lon = m78.LAT1, m78.LON1
    la2, lo2 = np.repeat(lat[:, None], 360, 1), np.repeat(lon[None, :], 180, 0)
    fmask = np.isfinite(m85.read_grd("forestmask10perc")[0])[::-1]  # the Anderegg mask is north-to-south, flipped to south-to-north
    s20 = m85.read_grd("S20dist_final")[0][::-1]
    w = np.cos(np.deg2rad(la2))
    regs = {"全球": fmask, **{k: f(lo2, la2) & fmask for k, f in m59.CONTINENTS.items()}}
    rm = lambda a, mk: np.nansum(a[..., mk] * w[mk], -1) / np.nansum(np.isfinite(a[..., mk]) * w[mk], -1)
    L = ["=" * 78, "87 — 火以外自然扰动的气候响应：CMIP6 土壤水干旱频率倍增因子（林地格点，1°）", "=" * 78,
         f"模式 {len(S)} 个；倍增因子 = 未来 f10 / 0.10（基准 1985–2014）", ""]
    for i, sc in enumerate(m78.SCEN):
        for j, pn in enumerate(m78.PERIODS):
            L += [f"{sc} {pn}（{m78.PERIODS[pn][0]}–{m78.PERIODS[pn][1]}）",
                  f"  {'大区':8s} {'中位':>6s} {'[25–75%]':>13s} {'>1 模式占比':>10s} {'σ':>6s}"]
            for nm, mk in regs.items():
                v = np.log(rm(f10[:, i, j], mk) / 0.10)
                q = np.exp(np.percentile(v, [25, 50, 75]))
                L.append(f"  {nm:8s} {q[1]:6.2f} [{q[0]:.2f}–{q[2]:.2f}] {np.mean(v > 0):10.0%} {v.std(ddof=1):6.2f}")
            L.append("")
    i245 = list(m78.SCEN).index("ssp245")
    L += ["对照 Seidl 2020（过程模型，SSP2-4.5 本世纪末，温带/北方；倍增因子 = 1 + %/100）与土壤水倍增因子（SSP2-4.5 远期）",
          f"  {'大区':8s} {'S20 格点':>8s} {'S20':>6s} {'土壤水':>7s} {'空间相关':>8s}"]
    smed = np.exp(np.nanmedian(np.log(f10[:, i245, 1] / 0.10), 0))
    for nm, mk in regs.items():
        ok = mk & np.isfinite(s20) & np.isfinite(smed)
        if ok.sum() < 30:
            continue
        a = 1 + s20[ok] / 100
        L.append(f"  {nm:8s} {int(ok.sum()):8d} {np.median(a):6.2f} {np.median(smed[ok]):7.2f} {np.corrcoef(a, smed[ok])[0, 1]:+8.2f}")
    out = {}
    with np.errstate(all="ignore"):
        lg = np.log(np.maximum(f10, 1e-3) / 0.10)
    for i, sc in enumerate(m78.SCEN):
        for j, pn in enumerate(("near", "far")):
            out[f"{sc}_{pn}_median"] = np.exp(np.nanmedian(lg[:, i, j], 0)).astype("float32")
            out[f"{sc}_{pn}_logsd"] = np.nanstd(lg[:, i, j], 0, ddof=1).astype("float32")
    np.savez_compressed(NPZ, lat=lat, lon=lon, forest=fmask, **out)
    L += ["",
          "读法",
          "  · 倍增因子乘在 GFC × GFW「其他自然扰动」的当前危险率上；火灾部分用脚本 86 的 ISIMIP3b 倍增因子",
          "  · 假定干旱致死与虫害的危险率与土壤水干旱月份的频率成正比；热浪对死亡的额外作用（「更热的干旱」）未计入，偏低",
          "  · 表层土壤水（约 10 cm）比根区对降水更敏感；用的是各模式自身的分位数，绝对值不可比"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
