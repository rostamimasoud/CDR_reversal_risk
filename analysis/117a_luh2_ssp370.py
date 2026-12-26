"""117a - the forest-conversion hazard of LUH2 AIM SSP3-7.0 (same definition and cells as script 76), added to the multi-region main setting.

Data: ../luh2/transitions_AIM-ssp370.nc (luh.umd.edu, LUH2 v2f AIM ssp370, 2015-2100).
Definition: as 76 - forest (primf, secdf) to cropland, pasture, rangeland, urban; forest area updated yearly; hazard = conversion / current forest. Calibration B = multiply by the regional k (GFC deforestation + shifting / LUH2 historical deforestation, 2001-2014; 76's k_map).
Output: out/wu/luh2_ssp370_hazard.npz (keys as 76: SSP370_P_raw, SSP370_P_cal, SSP370_h_2016_2030 ...), out/summary_117a.txt (each region alongside 76's three scenarios)"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m76 = _load("m76", "76_luh2_ssp_landuse.py")
FILE = "../luh2/transitions_AIM-ssp370.nc"
NPZ = "out/wu/luh2_ssp370_hazard.npz"
SUMMARY = "out/summary_117a.txt"


def main():
    B = m76.base()
    A, mask, la2, lo2 = B["A"], B["mask"], B["la2"], B["lo2"]
    flat = np.flatnonzero(mask.ravel())
    Af, f0 = A.ravel()[flat], B["f2015"].ravel()[flat]
    Z = np.load(m76.NPZ)
    kmap = Z["k_map"].ravel()[flat].astype("float64")
    conv, secdn, inflow = m76.read_ssp(FILE, flat)
    h, F = m76.propagate(f0, conv, secdn, inflow)
    P, Pc = m76.cum_prob(h), m76.cum_prob(np.minimum(h * kmap[None], 1.0))
    out = {}
    for key, arr in (("P_raw", P), ("P_cal", Pc)):
        g = np.full(720 * 1440, np.nan, "float32")
        g[flat] = arr
        out[f"SSP370_{key}"] = g.reshape(720, 1440)
    for a, b in m76.PERIODS:
        ip = (m76.YEARS >= a) & (m76.YEARS <= b)
        g = np.full(720 * 1440, np.nan, "float32")
        g[flat] = h[ip].mean(0)
        out[f"SSP370_h_{a}_{b}"] = g.reshape(720, 1440)
    np.savez_compressed(NPZ, **out)
    pw = f0 * Af
    L = ["=" * 78, "117a — LUH2 AIM SSP3-7.0 的林地转换（同 76 口径），与 76 的三个情景并列", "=" * 78,
         f"林地转换 2016–2100 合计 {(conv * Af).sum() / 1e6:.2f} Mkm²（76：SSP1-2.6 / SSP2-4.5 / SSP5-8.5 见 summary_76）", "",
         "  2015–2100 累计转换概率（按 2015 年林地面积加权）：A 原始 / B 标定",
         f"  {'大区':8s} │ " + " ".join(f"{s:>15s}" for s in ("SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"))]
    reg = {"全球": np.ones(len(flat), bool), **{cn: f(lo2, la2).ravel()[flat] for cn, f in m76.m59.CONTINENTS.items()}}
    Pall = {t: (Z[f"{t}_P_raw"].ravel()[flat], Z[f"{t}_P_cal"].ravel()[flat]) for t in ("SSP126", "SSP245", "SSP585")}
    Pall["SSP370"] = (P, Pc)
    for cn, mk in reg.items():
        w = pw[mk]
        cells = []
        for t in ("SSP126", "SSP245", "SSP370", "SSP585"):
            a, b = Pall[t]
            cells.append(f"{(a[mk] * w).sum() / w.sum():6.1%} / {(b[mk] * w).sum() / w.sum():5.1%}")
        L.append(f"  {cn:8s} │ " + " ".join(f"{x:>15s}" for x in cells))
    tot = lambda a, mk: (a[:, mk] * Af[mk]).sum(1)
    L += ["", "  SSP3-7.0 各时段的林地转换（千 km²/年）与危险率（%/年 = 转换 / 当年林地，同 76 第二节）",
          f"  {'大区':8s} │ " + " ".join(f"{f'{a}–{b % 100:02d}':>8s}" for a, b in m76.PERIODS) + " │ "
          + " ".join(f"{f'h {a}–{b % 100:02d}':>10s}" for a, b in m76.PERIODS)]
    for cn, mk in reg.items():
        cp, hp = [], []
        for a, b in m76.PERIODS:
            ip = (m76.YEARS >= a) & (m76.YEARS <= b)
            cc, fa = tot(conv[ip], mk), tot(F[ip], mk)
            cp.append(cc.mean())
            hp.append((cc / fa).mean())
        L.append(f"  {cn:8s} │ " + " ".join(f"{x / 1e3:8.1f}" for x in cp) + " │ " + " ".join(f"{x * 100:10.3f}" for x in hp))
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
