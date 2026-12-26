"""97 - test hypotheses H3, H3b and H6 on the pilot (three Pacific states, 90's model).

H3 (time weighting): the cooling-weighted expected loss / the carbon-weighted expected loss. The plan's numbers (0.95 to 0.53) assume permanent storage (carbon loss = 1, cooling loss Delta = Psi(T_H - t)); afforestation is a gradually filling store, an early reversal loses a small stock A(t) but all later uptake, so the two stores are computed separately with each cell's actual hazard path (SSP3-7.0), the reversal-time distribution, the expectations analytically (no sampling).
H3b (mechanisms drift at different rates): optimise the two-measure portfolio on the historical hazard (multiplier 1), then evaluate under the SSP3-7.0 hazard - each mechanism's share of the expected loss, the CVaR relative to the ceiling, against the portfolio optimised on the scenario hazard; horizons 50 and 100 years.
H6 (the attainable ceiling is lowered): theorem reversal-ceiling, eta_max = kappa^2/(1 + kappa^2), kappa_max = max_{d>=0} mu'd / sqrt(d'(Sigma + Sigma_R)d). Sigma: the base framework's cooling uncertainty as a cell-common relative standard deviation s, set so eta_max = 0.78 without reversal (the base paper's durable-measure ceiling), i.e. Sigma = s^2 mu mu', s = sqrt(1/0.78 - 1); then kappa_max^-2 = s^2 + min_{mu'd=1, d>=0} d' Sigma_R d. Sigma_R: the covariance of the cooling loss per unit (definition reversal-cov), estimated from K = 20000 scenarios, with the independence and sample-noise checks. Portfolios: all cells; California only; Oregon only; 250 km and 50 km disks centred on northern California and central Oregon.
Output: out/summary_97.txt"""
import importlib.util as ilu
import numpy as np
import osqp
from scipy import sparse
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
SUMMARY = "out/summary_97.txt"
H = m90.H
ETA0 = 0.78
S_CLIM = np.sqrt(1 / ETA0 - 1)


def timing_density(Hc):
    """Hc (H, M) cumulative hazard to the per-year reversal probability f (H, M)."""
    S = np.exp(-Hc)
    S0 = np.vstack([np.ones((1, Hc.shape[1])), S[:-1]])
    return S0 - S


def h3(md):
    f = timing_density(np.minimum(md.Hf + md.Ho, 1e6))           # whichever mechanism occurs first (independence approximation, expectation only)
    ts = np.arange(H) + 0.5
    A = 1 - np.exp(-ts / m90.TAU_G)
    perm = np.array([m90.Psi(H - t) for t in ts]) / m90.Psi(H)
    aff_cool = (f * md.dl[:, None]).sum(0) / md.binf
    aff_carb = (f * A[:, None]).sum(0) / (1 - np.exp(-H / m90.TAU_G))
    perm_cool = (f * perm[:, None]).sum(0)
    perm_carb = f.sum(0)
    mt = (f * ts[:, None]).sum(0) / np.maximum(f.sum(0), 1e-12)
    return dict(aff=aff_cool / aff_carb, perm=perm_cool / perm_carb, p=f.sum(0), mt=mt,
                aff_cool=aff_cool, aff_carb=aff_carb, perm_cool=perm_cool, perm_carb=perm_carb)


def h3_const(tau_mean):
    """The H3 definition: constant hazard 1/tau, permanent storage."""
    ts = np.arange(H) + 0.5
    f = np.exp(-(ts - 0.5) / tau_mean) - np.exp(-(ts + 0.5) / tau_mean)
    perm = np.array([m90.Psi(H - t) for t in ts]) / m90.Psi(H)
    A = 1 - np.exp(-ts / m90.TAU_G)
    dl = m90.forest_cooling()[1] / m90.forest_cooling()[0]
    return (f * perm).sum() / f.sum(), (f * dl).sum() / ((f * A).sum() / (1 - np.exp(-H / m90.TAU_G)))


def losses_by_mech(md, Cf, Co, Gf, Go):
    Zf = (m88.m66_chol(Cf) @ Gf).T
    Zo = (m88.m66_chol(Co) @ Go).T
    Tf, To = m90.rev_time(Zf, md.Hf), m90.rev_time(Zo, md.Ho)
    T = np.minimum(Tf, To)
    hit = T < H
    L = np.where(hit, md.dl[np.minimum(T, H - 1)], 0.0)
    return L, (Tf <= To) & hit, (To < Tf) & hit, T


def ceiling_VR(Lsub, mu):
    """min d' Sigma_R d s.t. mu'd = 1, d >= 0; Sigma_R the sample covariance of Lsub (the L' form avoids the explicit matrix: d' Sigma d = ||X d||^2/(K-1))."""
    K, n = Lsub.shape
    S = np.cov(Lsub, rowvar=False)
    sc = float(np.mean(np.diag(S)))
    P = sparse.triu(sparse.csc_matrix(2 * S / sc), format="csc")
    A = sparse.vstack([sparse.csr_matrix(mu[None]), sparse.identity(n)], format="csc")
    lo = np.r_[1.0, np.zeros(n)]
    hi = np.r_[1.0, np.full(n, np.inf)]
    pr = osqp.OSQP()
    pr.setup(P, np.zeros(n), A, lo, hi, eps_abs=1e-10, eps_rel=1e-10, max_iter=400000, polishing=True, verbose=False)
    r = pr.solve()
    d = np.maximum(r.x, 0)
    d = d / (mu @ d)
    return float(d @ S @ d), d, r.info.status


def eta(VR):
    k2 = 1 / (S_CLIM ** 2 + VR)
    return k2 / (1 + k2)


def horizon_cooling(T):
    from scipy.integrate import quad
    Ap = lambda s: np.exp(-s / m90.TAU_G) / m90.TAU_G
    A = lambda s: 1 - np.exp(-s / m90.TAU_G)
    binf = quad(lambda s: m90.Psi(T - s) * Ap(s), 0, T, limit=200)[0]
    dl = np.array([quad(lambda s: m90.Psi(T - s) * Ap(s), t, T, limit=200)[0] + A(t) * m90.Psi(T - t) for t in np.arange(T) + 0.5])
    return binf, dl


def soil_T(md_mult, T, theta=1.0):
    """The soil-carbon cooling over horizon T (as m90.soil_cooling, but the horizon variable)."""
    k = np.maximum((1 / m90.TAU_S) * (1 + theta * (md_mult - 1)), 0)
    A = np.exp(-(np.cumsum(k, 0) - 0.5 * k))
    w = np.array([m90.Psi(T - (t + 0.5)) for t in range(T)])
    return m90.Psi(T) - (w[:, None] * k * A).sum(0)


def main():
    rng = np.random.default_rng(97)
    tables = {0.9: m88.transfer_table(0.9)}
    md = m90.Model("ssp370", 1.0)
    M, c = md.M, md.c
    L = ["=" * 78, "97 — H3、H3b、H6 在试点上的检验（太平洋三州，SSP3-7.0，φ = 0.9 + σ）", "=" * 78, ""]

    # H3
    r = h3(md)
    w = r["p"]
    L += ["H3　冷却加权 / 碳加权的期望损失（各格点按实际危险率路径解析求期望；括号内为逆转概率加权的平均）",
          f"  永久储存（方案 H3 的口径）：格点中位 {np.median(r['perm']):.2f}（加权 {np.sum(r['perm_cool']) / np.sum(r['perm_carb']):.2f}）",
          f"  造林（逐步吸收，τ_g = 28 年）：格点中位 {np.median(r['aff']):.2f}（加权 {np.sum(r['aff_cool']) / np.sum(r['aff_carb']):.2f}）",
          f"  逆转时间（条件于百年内逆转）中位 {np.median(r['mt']):.0f} 年；按逆转时间分组的比值（永久 / 造林）："]
    for a, b in ((0, 45), (45, 50), (50, 55), (55, 60), (60, 100)):
        mk = (r["mt"] >= a) & (r["mt"] < b)
        if mk.sum() > 20:
            L.append(f"    {a}–{b} 年（{int(mk.sum())} 格）：{np.median(r['perm'][mk]):.2f} / {np.median(r['aff'][mk]):.2f}")
    L.append("  常数危险率（方案 H3 的设定）下，平均逆转时间 τ 与比值（永久 / 造林）："
             + "，".join(f"τ={t} 年 {h3_const(t)[0]:.2f}/{h3_const(t)[1]:.2f}" for t in (5, 20, 44, 100, 200, 500)))
    L.append("")


    # H3b
    Cf, Co = md.corr(0.9, True, tables)
    L += ["H3b　按历史危险率选址的组合，在 SSP3-7.0 危险率下的表现（两措施，CVaR 上限按各自危险率的最小可达值 × 1.2）",
          f"  {'核算期':6s} {'倍增因子（火 / 其他，远期中位）':>26s} │ {'设计：火/其他 期望损失份额':>24s} {'实际':>14s} {'其他份额之比':>10s} │ "
          f"{'实际 CVaR / 设计上限':>16s} {'按情景优化的成本差':>14s}"]
    fn, ff = m88.multipliers(c, "fire", "ssp370")
    on, of = m90.mult_other(c, "ssp370")
    for T in (50, 100):
        binf, dl = horizon_cooling(T) if T != H else (md.binf, md.dl)
        out = {}
        for tag, (a1, b1, a2, b2) in (("hist", (np.ones(M), np.ones(M), np.ones(M), np.ones(M))), ("proj", (fn, ff, on, of))):
            Hf, pf, _ = m90.path(c["r_fire"], a1, b1)
            Ho, po, mdd = m90.path(c["r_other"], a2, b2)
            Hf, Ho = Hf[:T], Ho[:T]
            Zf = (m88.m66_chol(Cf) @ md.Gf).T
            Zo = (m88.m66_chol(Co) @ md.Go).T
            Tf, To = m90.rev_time(Zf, Hf), m90.rev_time(Zo, Ho)
            Tm = np.minimum(Tf, To)
            hit = Tm < T
            Lm = np.where(hit, dl[np.minimum(Tm, T - 1)], 0.0)
            out[tag] = dict(L=Lm, fire=(Tf <= To) & hit, other=(To < Tf) & hit, bs=soil_T(mdd[:T], T))
        md_b, md_d = md.binf, md.dl
        md.binf, md.dl = binf, dl
        res = {}
        for tag in ("hist", "proj"):
            md.bs = out[tag]["bs"]
            rr, cap = m90.optimise(md, out[tag]["L"], m90.COST_IPCC, True)
            res[tag] = (rr, cap)
        md.binf, md.dl = md_b, md_d
        u = res["hist"][0]["uf"]
        sh = lambda o: (((o["L"] * o["fire"]) @ u).mean(), ((o["L"] * o["other"]) @ u).mean())
        dsg, act = sh(out["hist"]), sh(out["proj"])
        dsh, ash = dsg[1] / sum(dsg), act[1] / sum(act)
        Lp = out["proj"]["L"] @ u
        cvar = np.sort(Lp)[int(m90.BETA * len(Lp)):].mean()
        L.append(f"  {T:4d} 年 {np.median(ff):11.2f} / {np.median(of):.2f}{'':10s} │ {1 - dsh:10.1%} / {dsh:6.1%}  {1 - ash:6.1%} / {ash:5.1%} {ash / max(dsh, 1e-12):10.2f} │ "
                 f"{cvar / res['hist'][1]:16.2f} {(res['hist'][0]['cost'] / res['proj'][0]['cost'] - 1) * 100:+13.1f}%")
        print(L[-1], flush=True)
    L.append("  （「成本差」= 历史危险率下的最优成本相对按情景危险率优化的成本；「实际 CVaR / 设计上限」> 1 即风险约束被突破）")
    L.append("")


    # H6
    K6 = 20000
    Gf, Go = rng.standard_normal((M, K6)), rng.standard_normal((M, K6))
    Lc, _, _, _ = losses_by_mech(md, Cf, Co, Gf, Go)
    I = np.eye(M)
    Li, _, _, _ = losses_by_mech(md, I, I, Gf, Go)
    mu = md.binf - Lc.mean(0)
    P = m88.m59.xyz(c["lat"], c["lon"])
    def disc(la, lo, R):
        q = m88.m59.xyz(np.array([la]), np.array([lo]))
        d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P - q, axis=1) / 2, 0, 1))
        return d <= R
    regs = {"全部格点": np.ones(M, bool), "只加州": c["state"] == 0, "只俄勒冈": c["state"] == 1, "只华盛顿": c["state"] == 2,
            "加州北部半径 250 km": disc(40.5, -122.5, 250), "加州北部半径 50 km": disc(40.5, -122.5, 50),
            "俄勒冈中部半径 250 km": disc(44.0, -121.5, 250), "俄勒冈中部半径 50 km": disc(44.0, -121.5, 50)}
    L += [f"H6　可达置信度上限 η_max（定理 reversal-ceiling；无逆转风险时为 {ETA0}；Σ_R 由 {K6} 个情景估计；只造林）",
          f"  {'组合范围':22s} {'格点':>5s} │ {'独立（解析）':>10s} {'独立（样本）':>10s} {'相关':>8s} │ {'相关使上限降低':>12s} {'最优方向的有效格点':>14s}"]
    for nm, mk in regs.items():
        n = int(mk.sum())
        if n < 3:
            continue
        mus = md.binf - Li[:, mk].mean(0)
        var_i = Li[:, mk].var(0, ddof=1)
        VR_ind = 1 / np.sum(mus ** 2 / np.maximum(var_i, 1e-12))
        VR_is, _, _ = ceiling_VR(Li[:, mk], mus)
        VR_c, d, st = ceiling_VR(Lc[:, mk], mu[mk])
        neff = d.sum() ** 2 / (d ** 2).sum()
        e_i, e_is, e_c = eta(VR_ind), eta(VR_is), eta(VR_c)
        L.append(f"  {nm:22s} {n:5d} │ {e_i:10.3f} {e_is:10.3f} {e_c:8.3f} │ {e_i - e_c:12.3f} {neff:14.0f}")
        print(L[-1], flush=True)
    L += ["", "读法",
          "  · H3：冷却/碳之比 < 1 表示冷却加权的风险更低；造林是逐步吸收的储存，早逆转失去的是还没吸收的那部分冷却，比值可以 > 1",
          "  · H3b：按历史危险率选址时，增长更快的机制在实际期望损失中的份额高于设计份额，比值随核算期变化",
          "  · H6：Σ 取为全格点共同的相对不确定性，使无逆转时 η_max = 0.78；独立（样本）与独立（解析）之差是情景数有限造成的估计噪声"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
