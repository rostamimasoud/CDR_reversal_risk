"""112 - all six measures of the base framework enter the pilot portfolio (three Pacific states, SSP3-7.0, hazard Cox + LANDFIRE floor, phi = 0.9 + sigma main).

Measures and storage (base-paper scripts/scenarios.py):
  afforestation  per cell, gradual uptake tau_g = 28 yr, reversal by the fire/other-disturbance spatial hazard (as 90).
  soil carbon    per cell, exponential release tau = 25 yr, drought-accelerated release (theta = 1), no reversal event (as 90).
  biochar        site-independent, exponential release tau = 350 yr.
  wood products  site-independent, delayed release tau = 55 yr: b = Psi(T) - Psi(T - 55).
  BECCS          site-independent, permanent: b = Psi(T).
  DACCS          site-independent, permanent: b = Psi(T).
  The last four have no spatial reversal mechanism and deliver certain cooling, outside the CVaR.
Costs (USD/t, peak stock): IPCC AR6 chapter 12 midpoints - afforestation 120, soil carbon 27.5, biochar 177.5 (10-345), BECCS 207.5 (15-400), DACCS 200 (100-300); wood products has no chapter-12 range, so 60 from the base paper. Sensitivity: base-paper costs 30 / 45 / 110 / 60 / 150 / 400.
Capacity: afforestation and soil carbon one unit per cell (1803 total); the last four scaled by the base-paper ratio of global ceiling to afforestation ceiling (biochar 0.6, wood 0.4, BECCS 0.5, DACCS 0.3 x 1803); sensitivity x 0.5 and x 2.
Cost function as the base paper: C = c r (u/r)^gamma / gamma, r = half the capacity, gamma = 1.6.
Constraints as the pilot: expected cooling >= 0.25 x all-afforestation b_infinity; CVaR_0.95 (afforestation loss) <= 1.2 x the afforestation-only minimum.
Comparisons: two measures (current pilot); six measures; six measures without reversal risk.
Output: out/summary_112.txt"""
import importlib.util as ilu
import numpy as np
from scipy.cluster.vq import kmeans2


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
m96 = _load("m96", "96_decomposition.py")
SUMMARY = "out/summary_112.txt"
H = m90.H
EXTRA = ("biochar", "wood", "beccs", "daccs")
LAB = {"forest": "造林", "soil": "土壤碳", "biochar": "生物炭", "wood": "木材产品", "beccs": "BECCS", "daccs": "DACCS"}
COST_IPCC = dict(forest=120.0, soil=27.5, biochar=177.5, wood=60.0, beccs=207.5, daccs=200.0)
COST_BASE = dict(forest=30.0, soil=45.0, biochar=110.0, wood=60.0, beccs=150.0, daccs=400.0)
CAPREL = dict(biochar=0.6, wood=0.4, beccs=0.5, daccs=0.3)


def cooling_extra():
    Psi = m90.Psi
    k = 1 / 350.0
    ts = np.arange(H) + 0.5
    bio = Psi(H) - sum(Psi(H - t) * k * np.exp(-k * t) for t in ts)
    return dict(biochar=bio, wood=Psi(H) - Psi(H - 55.0), beccs=Psi(H), daccs=Psi(H))


def solve(md, L, cost, capmul=1.0, extra=True, risk=True, labels=None, cap_frac=None):
    M = md.M
    bx = cooling_extra()
    caps = {k: CAPREL[k] * M * capmul for k in EXTRA}
    bf = md.binf - L.mean(0) if risk else np.full(M, md.binf)
    Lr = L if risk else np.zeros_like(L)
    cols_b = [bf, md.bs]
    cols_c = [np.full(M, cost["forest"]), np.full(M, cost["soil"])]
    labs = [labels, labels]
    if extra:
        for j, k in enumerate(EXTRA):
            cols_b.append(np.array([bx[k] * caps[k]]))
            cols_c.append(np.array([cost[k] * caps[k]]))
            labs.append(np.array([labels.max() + 1 + j]))
    b = np.concatenate(cols_b)
    cvec = np.concatenate(cols_c)
    lab = np.concatenate(labs)
    n = len(b)
    Lmat = np.zeros((L.shape[0], n))
    Lmat[:, :M] = Lr
    B_E = 0.25 * M * md.binf
    cap = 1.2 * m90.min_cvar(L, md.binf - L.mean(0), md.bs, B_E, both=False) if risk else 1e12
    if cap_frac is not None:
        cap = cap_frac * B_E                                        # absolute ceiling: a fraction of the neutrality target
    dec = m96.decompose(Lmat, b, cvec, B_E, cap, lab)
    if not dec["ok"] or dec["slack"] > 1e-6:
        return None
    u = dec["u"]
    out = dict(cost=dec["cost"], uf=u[:M], us=u[M:2 * M])
    share = {"forest": u[:M] @ bf, "soil": u[M:2 * M] @ md.bs}
    if extra:
        for j, k in enumerate(EXTRA):
            out[k] = u[2 * M + j]
            share[k] = u[2 * M + j] * b[2 * M + j]
    tot = sum(share.values())
    out["share"] = {k: v / tot for k, v in share.items()}
    La = L @ u[:M]
    full = u[:M].sum() * md.binf + u[M:2 * M] @ md.bs + sum(out.get(k, 0) * b[2 * M + j] for j, k in enumerate(EXTRA) if extra)
    D = full - La
    out.update(EL=La.mean() / full, r95=D.mean() / np.quantile(D, 0.05), r99=D.mean() / np.quantile(D, 0.01),
               buf=np.quantile(La, 0.90) / max(La.mean(), 1e-12), buf_full=np.quantile(La, 0.90) / full,
               ca=u[:M][md.c["state"] == 0].sum() / max(u[:M].sum(), 1e-9), cvar_cap=cap)
    return out


def row(nm, r):
    if r is None:
        return f"  {nm:34s} 求解失败"
    sh = " ".join(f"{r['share'].get(k, 0):6.0%}" for k in ("forest", "soil") + EXTRA)
    return (f"  {nm:34s} │ {r['cost']:8.0f} │ {sh} │ {r['EL']:6.3f} {r['r95']:6.2f} {r['buf']:6.2f} {r['buf_full']:7.1%} │ {r['ca']:5.0%}")


def main():
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    bx = cooling_extra()
    L = ["=" * 78, "112 — 基础框架六种措施进入试点组合（太平洋三州，SSP3-7.0，危险率 Cox + LANDFIRE 下限）", "=" * 78,
         "每单位峰值储量的百年冷却：造林 b∞ %.2f，土壤碳中位 %.2f，生物炭 %.2f，木材产品 %.2f，BECCS / DACCS %.2f"
         % (md.binf, np.median(md.bs), bx["biochar"], bx["wood"], bx["beccs"]),
         "容量（单位）：造林、土壤碳各 %d；" % md.M + "，".join(f"{LAB[k]} {CAPREL[k] * md.M:.0f}" for k in EXTRA), "",
         f"  {'情形':34s} │ {'成本':>8s} │ " + " ".join(f"{LAB[k]:>6s}" for k in ("forest", "soil") + EXTRA)
         + f" │ {'E[L]/全额':>6s} {'α比.95':>6s} {'Φ*/E[L]':>6s} {'押金/全额':>7s} │ {'加州':>5s}",
         f"  {'':34s} │ {'':8s} │ {'各措施占交付冷却':^47s} │"]
    res = {}
    for cn, phi in (("φ=0 + σ", 0.0), ("φ=0.9 + σ", 0.9), ("φ=1 + σ", 1.0)):
        Cf, Co = md.corr(phi, True, tables)
        Ls = md.loss(Cf, Co)
        res[cn] = Ls
        for nm, kw in ((f"两措施，{cn}", dict(extra=False)), (f"六措施，{cn}", dict(extra=True))):
            r = solve(md, Ls, COST_IPCC, labels=lab, **kw)
            L.append(row(nm, r))
            print(L[-1], flush=True)
    Ls = res["φ=0.9 + σ"]
    L.append("")
    for nm, kw in (("六措施，没有逆转风险", dict(risk=False)), ("六措施，基础论文成本", dict(cost=COST_BASE)),
                   ("两措施，基础论文成本", dict(cost=COST_BASE, extra=False)),
                   ("六措施，后四种容量 × 0.5", dict(capmul=0.5)), ("六措施，后四种容量 × 2", dict(capmul=2.0))):
        cost = kw.pop("cost", COST_IPCC)
        r = solve(md, Ls, cost, labels=lab, **kw)
        L.append(row(nm + "（φ=0.9 + σ）", r))
        print(L[-1], flush=True)
    L += ["", "  CVaR 上限改为中性目标的固定比例（试点的 1.2 × 只造林最小值约为目标的 60%，在六措施组合里不起作用）"]
    for q in (0.20, 0.10, 0.05, 0.02):
        for nm, ex in ((f"两措施，CVaR ≤ {q:.0%} 目标", False), (f"六措施，CVaR ≤ {q:.0%} 目标", True)):
            r = solve(md, Ls, COST_IPCC, labels=lab, extra=ex, cap_frac=q)
            L.append(row(nm, r))
            print(L[-1], flush=True)
    L += ["", "读法",
          "  · 份额 = 各措施在期望交付冷却中的份额；E[L]/全额 = 期望冷却损失占无逆转冷却；α比与押金按全组合计（只有造林有逆转损失）",
          "  · 后四种没有空间逆转机制，所以逆转风险只通过造林进入：风险越大，最优组合越多地换成耐久措施",
          "  · 「没有逆转风险」一行去掉造林的逆转损失与 CVaR 约束，是风险对组合构成影响的参照",
          "  · 六措施时试点的 CVaR 上限（1.2 × 只造林的最小可达值）不起作用，造林份额的下降来自中性约束按期望交付计：逆转概率约 0.5 的造林，每单位期望交付只有约一半"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
