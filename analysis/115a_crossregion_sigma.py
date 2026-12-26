"""115a - multi-region input one: the between-model correlation of each region's climate-response multiplier (the cross-region correlation kappa of the common multiplier).

Fire: 27 ISIMIP3b combinations (fire model x climate model), the area-weighted burned fraction of each region's forest cells, the log ratio of SSP3-7.0 late century (2071-2100) to baseline (1985-2014).
Other disturbance: 14 CMIP6 models, the log of the soil-water drought-frequency multiplier of each region's forest cells (the average of SSP2-4.5 and SSP5-8.5 late century, the SSP3-7.0 proxy).
Per mechanism: each region's sigma (between-model standard deviation of the log ratio) and the cross-region correlation matrix kappa (Pearson over the combinations/models).
Regions: North America, Europe, northern Asia, South America, Oceania (the lon-lat boxes of script 59, consistent with the 67 fits).
Output: out/wu/crossregion_sigma.npz, out/summary_115a.txt"""
import os
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


REG = ("北美", "欧洲", "北亚", "南美", "大洋洲")
OUT = "out/wu/crossregion_sigma.npz"
SUMMARY = "out/summary_115a.txt"


def fire():
    m86 = _load("m86", "86_isimip_fire_response.py")
    m59 = _load("m59", "59_global_correlation.py")
    G = m86.grids()
    A, fm = G["A"], G["forest"]
    la2 = np.repeat(G["lat"][:, None], 720, 1)
    lo2 = np.repeat(G["lon"][None, :], 360, 0)
    masks = {r: m59.CONTINENTS[r](lo2, la2) & fm for r in REG}
    rmean = lambda a, mk: np.nansum(a[mk] * A[mk]) / np.sum(A[mk] * np.isfinite(a[mk]))
    C = m86.combos()
    rows = []
    for k, files in C.items():
        ref, _ = m86.annual_mean(files["historical"], 1850, *m86.REF)
        fut, _ = m86.annual_mean(files["ssp370"], 2015, 2071, 2100)
        rows.append([np.log(rmean(fut, masks[r]) / rmean(ref, masks[r])) for r in REG])
        print("fire", k, np.round(rows[-1], 2), flush=True)
    return np.array(rows), [f"{a}|{b}" for a, b in C]


def other():
    m78 = _load("m78", "78_cmip6_spei.py")
    m59 = _load("m59", "59_global_correlation.py")
    m85 = _load("m85", "85_anderegg2022_check.py")
    S = [np.load(f"{m78.DIR}/{f}") for f in sorted(os.listdir(m78.DIR)) if f.startswith("sm_")]
    f10 = np.stack([z["f10"] for z in S])
    lat, lon = m78.LAT1, m78.LON1
    la2, lo2 = np.repeat(lat[:, None], 360, 1), np.repeat(lon[None, :], 180, 0)
    fmask = np.isfinite(m85.read_grd("forestmask10perc")[0])[::-1]
    w = np.cos(np.deg2rad(la2))
    rm = lambda a, mk: np.nansum(a[..., mk] * w[mk], -1) / np.nansum(np.isfinite(a[..., mk]) * w[mk], -1)
    i245, i585 = list(m78.SCEN).index("ssp245"), list(m78.SCEN).index("ssp585")
    rows = []
    for r in REG:
        mk = m59.CONTINENTS[r](lo2, la2) & fmask
        a = np.log(rm(f10[:, i245, 1], mk) / 0.10)
        b = np.log(rm(f10[:, i585, 1], mk) / 0.10)
        rows.append((a + b) / 2)
    return np.array(rows).T


def main():
    fo = other()
    fi, combos = fire()
    L = ["=" * 78, "115a — 共同倍增因子的跨大区相关（模型间）", "=" * 78, ""]
    out = {}
    for nm, X, n in (("火（ISIMIP3b，27 组）", fi, "fire"), ("其他扰动（CMIP6 土壤水，14 个模式）", fo, "other")):
        ok = np.isfinite(X).all(1)
        X = X[ok]
        sig = X.std(0, ddof=1)
        K = np.corrcoef(X.T)
        out[f"{n}_sigma"], out[f"{n}_kappa"], out[f"{n}_logmult"] = sig, K, X
        L += [f"{nm}：有效组合 {ok.sum()}", "  σ（对数倍增因子的模型间标准差）：" + "，".join(f"{r} {s:.2f}" for r, s in zip(REG, sig)),
              "  跨大区相关 κ：", "        " + " ".join(f"{r:>6s}" for r in REG)]
        for i, r in enumerate(REG):
            L.append(f"  {r:6s} " + " ".join(f"{K[i, j]:6.2f}" for j in range(len(REG))))
        off = K[~np.eye(len(REG), dtype=bool)]
        L += [f"  非对角平均 {off.mean():+.2f}，范围 [{off.min():+.2f}, {off.max():+.2f}]", ""]
    np.savez(OUT, regions=np.array(REG), combos=np.array(combos), **out)
    L += ["读法",
          "  · κ 高表示一个模型在各大区同时偏高或偏低：气候响应的不确定性跨大陆共享，全球分散化消不掉它",
          "  · 27 组 / 14 个模式的样本相关误差约 ±0.2–0.3"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
