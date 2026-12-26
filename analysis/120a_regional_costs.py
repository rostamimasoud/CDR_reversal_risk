"""120a - the relative afforestation unit cost of each region (Sec. Cost data; Austin et al. 2020, supplementary data 4: the GTM global forest-sector model).

Data: afforestation abatement (GtCO2e/yr, 2035 and 2055) of 16 GTM regions at carbon prices $5, 20, 35, 50, 75, 100 (rising 1% or 3% per year).
Method: sum the GTM regions of each of the five regions into supply curves Q_r(P); P_r(x) = the carbon price where Q_r reaches x x Q_r($100) (piecewise-linear). The framework's power cost has marginal cost equal to the unit cost at half the capacity, so x = 0.5: c_r proportional to P_r(0.5), then normalised so the five-region mean is the IPCC midpoint 120 USD/t (mean unchanged, only the spread changes). Main 2055 and both price-growth rates averaged; sensitivity 2035, x = 0.25 / 0.75.
Region mapping: North America = Canada + US + Central America; Europe = EU Annex I + non-Annex I; northern Asia = Russia; South America = Brazil + rest; Oceania = Oceania.
Output: out/wu/regional_costs.npz, out/summary_120a.txt"""
import sys
import numpy as np
import xlsx_dump as X

SRC = "../costs_austin/MOESM4.xlsx"
REG = ("北美", "欧洲", "北亚", "南美", "大洋洲")
MAP = {"北美": ("Canada", "United States", "Central America"), "欧洲": ("European Union Annex I", "European Union Non-Annex I"),
       "北亚": ("Russia",), "南美": ("Brazil", "Rest of South America (Excludes Brazil)"), "大洋洲": ("Oceania",)}
PRICES = (5, 20, 35, 50, 75, 100)
AREA = np.array([598, 303, 379, 867, 43]) * 1e6        # the canopy area of each region's forest cells (ha, 1/6-degree cells with GFC 2000 canopy > 10%, the boxes of script 59)
OUT, SUMMARY = "out/wu/regional_costs.npz", "out/summary_120a.txt"


def table():
    rows = X.read(SRC)["Sheet1"]
    d, reg = {}, None
    for r in rows[2:]:
        if not r or len(r) < 6:
            continue
        reg = r[0] or reg
        sc = r[1]
        if not sc:
            continue
        p, g = sc.lstrip("$").split("@")
        d[(reg, int(p), g)] = (float(r[4]), float(r[5]))          # afforestation abatement 2035, 2055
    return d


def supply(d, region, year, growth):
    yi = 0 if year == 2035 else 1
    gs = ("1%", "3%") if growth == "avg" else (growth,)
    return np.array([np.mean([sum(d[(g, p, gg)][yi] for g in MAP[region]) for gg in gs]) for p in PRICES])


def price_at(Q, x):
    """The carbon price at which Q reaches x x Q($100) (Q linear between price points; the running maximum when Q is non-monotone)."""
    q = np.maximum.accumulate(Q)
    target = x * q[-1]
    if q[0] >= target:
        return PRICES[0] * target / max(q[0], 1e-12)
    return float(np.interp(target, q, PRICES))


def main():
    d = table()
    L = ["=" * 78, "120a — 各大区造林的相对单位成本（Austin et al. 2020，GTM 造林减排供给曲线）", "=" * 78, "",
         "  造林减排量（GtCO2e/年，2055，两种价格增速平均）",
         f"  {'大区':6s} │ " + " ".join(f"{f'${p}':>7s}" for p in PRICES)]
    for r in REG:
        L.append(f"  {r:6s} │ " + " ".join(f"{q:7.3f}" for q in supply(d, r, 2055, "avg")))
    out = {}
    L += ["", "  P_r(x)：达到 $100 时减排量的 x 倍所需的碳价（USD/tCO2）；成本 = 120 × P_r / 五区平均",
          f"  {'口径':22s} │ " + " ".join(f"{r:>6s}" for r in REG) + " │ " + " ".join(f"{r:>6s}" for r in REG)]
    for nm, year, x in (("自身潜力比例：2055，x = 0.5", 2055, 0.5), ("2035，x = 0.5", 2035, 0.5), ("2055，x = 0.25", 2055, 0.25), ("2055，x = 0.75", 2055, 0.75)):
        P = np.array([price_at(supply(d, r, year, "avg"), x) for r in REG])
        c = 120.0 * P / P.mean()
        out[nm] = c
        L.append(f"  {nm:22s} │ " + " ".join(f"{v:6.1f}" for v in P) + " │ " + " ".join(f"{v:6.0f}" for v in c))
    # equal-abatement definition: the carbon price at which each hectare of existing canopy reaches the same abatement q* (q* = half the minimum of each region's $100 abatement / canopy area)
    Q100 = np.array([supply(d, r, 2055, "avg")[-1] for r in REG]) * 1e9
    qstar = 0.5 * (Q100 / AREA).min()
    P = []
    for r, a in zip(REG, AREA):
        Q = supply(d, r, 2055, "avg") * 1e9
        P.append(price_at(Q, qstar * a / Q[-1]))
    P = np.array(P)
    nm = f"等量口径：2055，{qstar:.3f} t/ha/年"
    out[nm] = 120.0 * P / P.mean()
    L.append(f"  {nm:22s} │ " + " ".join(f"{v:6.1f}" for v in P) + " │ " + " ".join(f"{v:6.0f}" for v in out[nm]))
    np.savez(OUT, regions=np.array(REG), names=np.array(list(out)), cost=np.array(list(out.values())))
    L += ["", "读法",
          "  · 只用相对差异：五区平均保持 IPCC 第 12 章中点 120 USD/t；GTM 的造林包括土地机会成本与木材市场的反馈",
          "  · 供给曲线只到 $100，P_r(x) 是曲线位置的指标，不是绝对成本；中美洲在 GTM 里与北美合并进本框架的北美区",
          "  · 两种换算给出相反的南美排序：按各区自身潜力的比例，南美的供给在高价段才展开，所以显得贵；按每公顷林地的等量减排，",
          "    南美与北美最便宜、北亚最贵（俄罗斯在 GTM 里造林潜力很小）。本框架每格点容量相同，等量口径更接近，但它把生长速率也算进了成本",
          "  · 所以区域成本只作敏感性，不进主口径"]
    text = "\n".join(L)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
