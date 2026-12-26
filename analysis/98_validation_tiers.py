"""98 - the seven tiers of the Sec. 4.7 validation protocol.

1. independence limit: at rho = 0 the off-diagonal of Sigma_R (definition reversal-cov, exact via the bivariate-normal rectangle probability) is 0, and the Gaussian closed form of the buffer matches the independence formula (tolerance 1e-6). 2. perfect-correlation limit: as rho -> 1 Sigma_R converges to the comonotone covariance int Q_m Q_n - mu_m mu_n, and at C = 1 the sampler's buffer equals the sum of the project quantiles (1e-6). 3. static limit: a single point, rho = 0, constant hazard lambda permanent store, the compensation ratio tends to the constant-hazard ratio (exponential release tau = 1/lambda), checked against the base-paper cipo closed forms; alpha^risk/alpha -> 1 for many independent projects. 4. carbon-cooling limit: with Delta constant the Gaussian closed form equals the carbon-weighted form, and the sampler's loss equals the reversal count. 5. Monte Carlo consistency: the KS statistic of the standardised total loss against N(0,1) (5% critical 1.36/sqrt(K)); the large independent portfolio and the pilot (phi = 0.9 + sigma). 6, 7. empirical coverage and out-of-sample: summary of 34, 35, 80; add Australia's KS.
Output: out/summary_98.txt"""
import os
import sys
import importlib.util as ilu
import numpy as np
from scipy.special import owens_t
from scipy.stats import norm, kstest
from scipy.integrate import quad


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")
SUMMARY = "out/summary_98.txt"
T_H = 100


def grid_cdf(e1, e2, r):
    """The bivariate standard-normal CDF on the grid e1 x e2 (+/-inf as +/-10)."""
    from scipy.stats import multivariate_normal as mvn
    a, b = np.clip(e1, -10, 10), np.clip(e2, -10, 10)
    if r >= 1.0:
        return norm.cdf(np.minimum(a[:, None], b[None, :]))
    if r == 0.0:
        return norm.cdf(a)[:, None] * norm.cdf(b)[None, :]
    pts = np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
    return mvn(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf(pts).reshape(len(a), len(b))


def cov_pair(p1, p2, r):
    """The covariance of two projects' cooling-loss contributions (eq: Sigma-R), summed exactly over the rectangle probabilities of the latent-variable intervals."""
    e1, v1 = p1
    e2, v2 = p2
    F = grid_cdf(e1, e2, r)
    P = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
    m1 = (np.diff(norm.cdf(np.clip(e1, -10, 10))) * v1).sum()
    m2 = (np.diff(norm.cdf(np.clip(e2, -10, 10))) * v2).sum()
    return float(v1 @ P @ v2 - m1 * m2), m1, m2


def project(h, T=T_H, const=None):
    """A permanent store with constant annual reversal probability h, the same convention as the 88/90 sampler: W = Phi(-Z),
    year t reverses iff S_t <= W < S_{t-1}, S_t = (1 - h)^(t+1), i.e. -Phi^-1(S_{t-1}) < Z <= -Phi^-1(S_t)
    (small Z reverses early, the mirror of the plan's large Z, same copula). Return the ascending Z segment points and the
    loss of each segment; with const given, Delta == const (the carbon-cooling limit)."""
    S = (1 - h) ** (np.arange(T) + 1)
    edges = np.r_[-np.inf, -norm.ppf(S), np.inf]
    g = np.full(T, const) if const is not None else np.array([m66.delta_cool(t + 0.5, float(T)) for t in range(T)])
    return edges, np.r_[g, 0.0]


def sample(proj_list, C, K, rng):
    """As the 88/90 sampler: Z ~ N(0, C), the loss from the segment points."""
    w, V = np.linalg.eigh(C)
    Z = ((V * np.sqrt(np.clip(w, 0, None))) @ rng.standard_normal((len(C), K))).T
    return np.stack([v[np.searchsorted(e, Z[:, i], side="left") - 1] for i, (e, v) in enumerate(proj_list)], 1)


def main():
    rng = np.random.default_rng(98)
    z = norm.ppf(0.90)
    L = ["=" * 78, "98 — 方案 §4.7 七级检验", "=" * 78, ""]
    psi = m66.Psi(float(T_H))

    # 1. independence limit
    hs = [0.002, 0.005, 0.01, 0.02]
    P = [project(h) for h in hs]
    c0 = max(abs(cov_pair(P[a], P[b], 0.0)[0]) for a in range(4) for b in range(a + 1, 4))
    var = np.array([cov_pair(p, p, 1.0)[0] for p in P])           # own variance (the r = 1 diagonal)
    mu = np.array([cov_pair(p, p, 0.0)[1] for p in P])
    u = np.array([1.0, 2.0, 0.5, 1.5])
    SR = np.diag(var)
    for a in range(4):
        for b in range(a + 1, 4):
            SR[a, b] = SR[b, a] = cov_pair(P[a], P[b], 0.0)[0]
    f_mat = (u @ mu + z * np.sqrt(u @ SR @ u)) / (u.sum() * psi)
    f_ind = (u @ mu + z * np.sqrt((u ** 2 * var).sum())) / (u.sum() * psi)
    Ls = sample(P, np.eye(4), 400_000, rng) @ u
    L += ["一　独立极限（ρ = 0）",
          f"  Σ_R 非对角元最大绝对值 {c0:.2e}（容差 1e-6）；押金比例：由 Σ_R 算 {f_mat:.10f}，独立公式 {f_ind:.10f}，差 {abs(f_mat - f_ind):.1e}",
          f"  抽样器（40 万情景）：均值 {Ls.mean():.4f} vs 解析 {u @ mu:.4f}；方差 {Ls.var():.4f} vs 解析 {(u ** 2 * var).sum():.4f}", ""]

    # 2. perfect-correlation limit
    cx = np.array([cov_pair(P[a], P[b], 1.0)[0] for a in range(4) for b in range(a + 1, 4)])
    gaps = {}
    for one_m in (1e-2, 1e-3, 1e-4, 1e-5):
        c1 = np.array([cov_pair(P[a], P[b], 1 - one_m)[0] for a in range(4) for b in range(a + 1, 4)])
        gaps[one_m] = np.max(np.abs(c1 - cx))
    slope = np.polyfit(np.log(list(gaps)), np.log(list(gaps.values())), 1)[0]
    extrap = np.exp(np.polyval(np.polyfit(np.log(list(gaps)), np.log(list(gaps.values())), 1), np.log(1e-12)))
    Lc = sample(P, np.ones((4, 4)), 200_000, rng)
    q_sum = np.quantile(Lc @ u, 0.90, method="inverted_cdf")
    q_each = sum(uu * np.quantile(Lc[:, i], 0.90, method="inverted_cdf") for i, uu in enumerate(u))
    L += ["二　完全相关极限（ρ → 1）",
          "  Σ_R 与共单调协方差之差（最大）：" + "，".join(f"1−ρ = {k:.0e}: {v:.2e}" for k, v in gaps.items())
          + f"；随 (1 − ρ)^{slope:.2f} 收敛，外推到 1 − ρ = 1e-12 为 {extrap:.1e}（容差 1e-6）",
          f"  抽样器（C ≡ 1）：总损失的 90% 分位 {q_sum:.8f}，各项目分位之和 {q_each:.8f}，差 {abs(q_sum - q_each):.1e}", ""]


    # 3. static limit
    sys.path.insert(0, "../base_repo")
    from cipo_min.climate import AR6
    from cipo_min.profiles import PermanentRemoval, ExponentialRelease
    cm = AR6(feedback=False)                                       # this framework's Psi (script 28) without the carbon-climate feedback
    cm_fb = AR6(feedback=True)                                     # the base paper's default model
    bperm = float(PermanentRemoval().cooling(cm, float(T_H)))
    bperm_fb = float(PermanentRemoval().cooling(cm_fb, float(T_H)))
    L += ["三　静态极限：单点、ρ = 0、常数危险率 λ 的永久储存 vs Rostami 的指数释放（τ = 1/λ），交付冷却 / 永久移除的冷却",
          f"  {'λ（/年）':>8s} {'cipo 闭式':>10s} {'本框架（连续）':>13s} {'差':>9s} {'本框架（年步长）':>14s} {'cipo 含反馈':>10s} │ 大量独立项目 α^risk(0.95)/α：M = 10 / 100 / 1000"]
    for lam in (0.002, 0.005, 0.01, 0.02, 0.05):
        bc = float(ExponentialRelease(tau=1 / lam).cooling(cm, float(T_H))) / bperm
        bc_fb = float(ExponentialRelease(tau=1 / lam).cooling(cm_fb, float(T_H))) / bperm_fb
        ours = 1 - quad(lambda t: lam * np.exp(-lam * t) * m66.Psi(T_H - t), 0, T_H, limit=200)[0] / psi
        e, v = project(1 - np.exp(-lam))
        md_ = 1 - (np.diff(norm.cdf(np.clip(e, -10, 10))) * v).sum() / psi
        rr = []
        for M in (10, 100, 1000):
            X = sample([(e, v)], np.eye(1), 200_000, rng)[:, 0]
            Xm = X[: (len(X) // M) * M].reshape(-1, M).mean(1)
            dl = psi - Xm
            rr.append(dl.mean() / np.quantile(dl, 0.05))
        L.append(f"  {lam:8.3f} {bc:10.6f} {ours:13.6f} {abs(bc - ours):9.1e} {md_:14.6f} {bc_fb:10.6f} │ " + " / ".join(f"{x:.4f}" for x in rr))
    L.append("  cipo 闭式取不含碳—气候反馈的 AR6 模型，与本框架的 Ψ 同口径；「cipo 含反馈」为the base paper's default model，交付冷却比值高 0.1–1.3%（反馈使移除的冷却略有增加）")
    L.append("")

    # 4. carbon-cooling limit
    from scipy.stats import multivariate_normal as mvn
    Pc = [project(h, const=1.0) for h in hs]
    pmax = 0.0
    for a in range(4):
        for b in range(a + 1, 4):
            for r in (0.2, 0.6):
                pa, pb = 1 - (1 - hs[a]) ** T_H, 1 - (1 - hs[b]) ** T_H
                ex = mvn(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([norm.ppf(pa), norm.ppf(pb)]) - pa * pb
                pmax = max(pmax, abs(cov_pair(Pc[a], Pc[b], r)[0] - ex))
    Ln = sample(Pc, np.eye(4), 1000, rng)
    L += ["四　碳—冷却极限（Δ ≡ 1）",
          f"  Σ_R 与指示变量协方差 Φ₂(z_m, z_n; ρ) − p_m p_n 之差最大 {pmax:.1e}（ρ = 0.2、0.6；容差 1e-6）；抽样损失全为整数：{bool(np.all(Ln == np.round(Ln)))}", ""]


    # 5. Monte Carlo consistency
    L += ["五　蒙特卡洛一致性：标准化总损失对 N(0, 1) 的 KS 统计量（5% 临界值 1.36/√K），及高斯闭式 CVaR_0.95 / 抽样 CVaR_0.95"]
    def ks_row(nm, La):
        zz = (La - La.mean()) / La.std()
        ks = kstest(zz, "norm").statistic
        cv_mc = np.sort(La)[int(0.95 * len(La)):].mean()
        cv_g = La.mean() + La.std() * norm.pdf(norm.ppf(0.95)) / 0.05
        L.append(f"  {nm:40s} K = {len(La):6d}  KS {ks:.4f}（临界 {1.36 / np.sqrt(len(La)):.4f}，{'通过' if ks < 1.36 / np.sqrt(len(La)) else '不通过'}）  "
                 f"CVaR 比 {cv_g / cv_mc:.3f}")
    hh = rng.uniform(0.002, 0.02, 2000)
    Pi = [project(h) for h in hh]
    ks_row("独立，M = 2000（增域渐近成立）", sample(Pi, np.eye(2000), 5000, rng).sum(1))
    m90 = _load("m90", "90_plan_portfolio_west.py")
    md = m90.Model("ssp370", 1.0)
    Cf, Co = md.corr(0.9, True, {0.9: m90.m88.transfer_table(0.9)})
    ks_row("试点，均匀造林，φ = 0.9 + σ（固定足迹）", md.loss(Cf, Co).sum(1))
    rho, p = 0.10, 0.3
    Ce = np.full((2000, 2000), rho)
    np.fill_diagonal(Ce, 1.0)
    he = 1 - (1 - p) ** (1 / T_H)
    Pe = [project(he, const=1.0)] * 2000
    frac = sample(Pe, Ce, 20000, rng).mean(1)
    ks_row("等相关 ρ = 0.1、p = 0.3、M = 2000（指示变量）", frac)
    vas = lambda x: norm.cdf((np.sqrt(1 - rho) * norm.ppf(np.clip(x, 1e-9, 1 - 1e-9)) - norm.ppf(p)) / np.sqrt(rho))
    ksv = kstest(frac, vas).statistic
    L.append(f"  {'同上，对 Vasicek 大组合分布':40s} K = {len(frac):6d}  KS {ksv:.4f}（临界 {1.36 / np.sqrt(len(frac)):.4f}，{'通过' if ksv < 1.36 / np.sqrt(len(frac)) else '不通过'}）")
    L.append("")

    # 6, 7. empirical tests
    m80 = _load("m80", "80_au_validation.py")
    frac_au, years, *_r, forest, land = m80.au_forest_cells()
    lf = (frac_au[:, forest] * 256.0).sum(1)[years <= 2023]
    split = int(len(lf) * 2 / 3)
    lg = np.log(lf[:split])
    from scipy.stats import lognorm
    ks_au = kstest(lf[split:], lambda x: lognorm.cdf(x, s=lg.std(ddof=1), scale=np.exp(lg.mean())))
    L += ["六、七　经验覆盖率与样本外（脚本 34、35、80；β = 0.95）",
          "  覆盖率（对数正态分位 / 现行协议代理）：加州 13/15 vs 9/15，澳洲林地 17/24 vs 10/24 —— 高于协议，但低于名义 95%",
          "  Brier 技巧（相对气候态）：加州 −0.03 vs −0.06，澳洲 −0.80 vs −0.82 —— 略优于协议代理，但都不优于气候态",
          f"  KS（前 2/3 拟合对数正态，后 1/3 检验）：加州 0.397（p = 0.086），澳洲 {ks_au.statistic:.3f}（p = {ks_au.pvalue:.3f}）", "",
          "读法",
          "  · 一至四是实现的数值检验，应在容差内通过；五检验高斯闭式的适用条件：独立大组合通过，固定足迹的相关组合不通过，",
          "    后者按 rem:fixed-footprint-limit 用大组合（Vasicek）分布或直接用抽样",
          "  · 六、七是经验检验：框架优于协议的部分成立，「覆盖率不低于名义水平」不成立（非平稳，见 §4.6）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
