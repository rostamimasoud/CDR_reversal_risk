"""24 - the minimal working version of G8: the core solver of the spatially explicit portfolio problem.

Design decisions and reasons:
1. Scenario CVaR, not the closed form. The original plan was SQP with the analytic gradient of eq. (24), but Meff is only 2-8 in practice (script 18), so the Berry-Esseen bound of theorem 2 gives 0.35-0.70 and a closed-form Gaussian 95% quantile is unreliable. Use the Rockafellar-Uryasev variational form instead (theorem 1, eq. (10)): an auxiliary variable t and one slack per scenario turn the CVaR constraint into linear constraints, exact on the sampled scenarios, no CLT needed.
2. Scenarios from a common shock plus a spatial field: r(s,t) = a(t) + e(s,t), a the common year effect (variance share rho_c), e the Matern-correlated spatial residual. This is exactly the common-shock structure.
3. Validation first: pass the Sec. 4.7 tier-three static limit (ell -> 0, constant hazard, constant cooling loss), where the result must reduce to an analytically checkable case.

This script only does one measure, one region, a manageable size (a few thousand cells), to get the G8 skeleton working as a callable solver for G6 (compensation ratio), G7 (buffer pool) and G9 (attainable ceiling)."""
import os, numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import kv, gamma as gammafn
from scipy.stats import norm

OUT = "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2024)


# ============================================================ field and scenarios
def matern_corr(d, ell, nu):
    d = np.asarray(d, float)
    out = np.ones_like(d)
    p = d > 0
    if p.any():
        t = d[p] / ell
        out[p] = (2 ** (1 - nu) / gammafn(nu)) * (t ** nu) * kv(nu, t)
    return np.nan_to_num(out, nan=1.0)


def build_grid(n_side, cell_km):
    """Square grid; return the cell coordinates (km)."""
    c = (np.arange(n_side) + 0.5) * cell_km
    X, Y = np.meshgrid(c, c)
    return np.column_stack([X.ravel(), Y.ravel()])


def corr_matrix(xy, ell, nu, rho_c):
    """Total correlation = common-shock floor + (1 - floor) x spatial decay.
    
    This is the matrix form of the common-shock definition, with J the all-ones matrix. The diagonal stays 1."""
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    R = matern_corr(d, ell, nu)
    C = rho_c + (1.0 - rho_c) * R
    np.fill_diagonal(C, 1.0)
    return C


def sample_losses(xy, ell, nu, rho_c, p_rev, delta, K):
    """Draw K scenarios of per-cell cooling loss (per unit deployed).
    
    Use the latent-Gaussian construction of definition 2: Z ~ N(0, C), reversal indicator = 1{Z > Phi^{-1}(1-p)}.
    Loss = delta (cooling-loss coefficient) x the indicator."""
    M = len(xy)
    C = corr_matrix(xy, ell, nu, rho_c)
    # Cholesky; add a small jitter when the correlation matrix is near-singular
    for jitter in (0.0, 1e-10, 1e-8, 1e-6):
        try:
            L = np.linalg.cholesky(C + jitter * np.eye(M))
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise RuntimeError("相关矩阵不可分解")
    Z = (L @ rng.standard_normal((M, K))).T          # (K, M)
    # p_rev may be a scalar or a per-cell vector (spatially heterogeneous marginal hazard)
    thr = norm.ppf(1.0 - np.asarray(p_rev, float))
    ind = (Z > thr[None, :] if np.ndim(p_rev) else Z > thr).astype(float)
    return ind * delta, C


def meff_empirical(loss, u):
    """The effective number of independent projects.
    
    Definition: with independent cells Var(total) = sum_i Var_i; with correlation Var(total) is larger.
    So Meff = sum_i Var_i / Var(total) x (nonzero cells), which reduces under equal weights and variance to
    M / (1 + (M-1) rho_bar), the form of corollary 2.
    
    The first version wrote M x var_cell / Var(total), dropping one M and giving Meff = 0.01,
    which is impossible (the effective number cannot be below 1), locating the bug."""
    contrib = loss * u[None, :]
    tot = contrib.sum(axis=1)
    var_i = contrib.var(axis=0, ddof=1)
    den = tot.var(ddof=1)
    if den <= 0:
        return np.inf
    nz = int((var_i > 0).sum())
    if nz == 0:
        return np.nan
    # sum var_i / Var(total) is 1 under independence and 1/nz under perfect correlation; times nz gives Meff
    return nz * var_i.sum() / den


# ============================================================ portfolio problem
def solve_portfolio(loss, b_cool, cost_u, gamma, cap, B_E, beta, C_bar,
                    verbose=False):
    """Minimum-cost portfolio, constraints: neutrality, capacity, CVaR.
    
    min  sum_m c_m(u_m)          strictly convex: c = cost_u u^gamma / gamma
    s.t. sum_m u_m b_m >= B_E    neutrality, eq. (20)
    0 <= u_m <= cap_m           capacity, eq. (21)
    CVaR_beta(L(u)) <= C_bar    risk, eq. (22)
    
    The CVaR uses Rockafellar-Uryasev: introduce t and z_k >= 0, exact on the sampled scenarios.
    (u, t) are the decision variables and z is eliminated analytically (the positive part)."""
    K, M = loss.shape
    inv = 1.0 / ((1.0 - beta) * K)

    # feasibility precheck: if the minimum attainable CVaR already exceeds the ceiling there is no solution; return (see min_cvar)
    if np.isfinite(C_bar):
        mc = min_cvar(loss, b_cool, cap, B_E, beta)
        if mc["cvar"] > C_bar * (1 + 1e-9):
            return dict(u=mc["u"], t=np.nan, cost=np.nan, cvar=mc["cvar"],
                        neutral=mc["neutral"], ok=False, nit=0,
                        msg=f"不可行：最小可达 CVaR {mc['cvar']:.2f} > C_bar {C_bar:.2f}",
                        infeasible=True, min_cvar=mc["cvar"])

    def cvar(u, t):
        ex = loss @ u - t
        return t + inv * np.sum(np.maximum(ex, 0.0))

    def obj(v):
        u = v[:M]
        return np.sum(cost_u * np.power(np.maximum(u, 0), gamma)) / gamma

    def obj_grad(v):
        u = v[:M]
        g = np.zeros_like(v)
        g[:M] = cost_u * np.power(np.maximum(u, 1e-300), gamma - 1.0)
        return g

    cons = [
        # neutrality
        dict(type="ineq",
             fun=lambda v: float(v[:M] @ b_cool - B_E),
             jac=lambda v: np.concatenate([b_cool, [0.0]])),
        # CVaR
        dict(type="ineq",
             fun=lambda v: float(C_bar - cvar(v[:M], v[M])),
             jac=lambda v: _cvar_jac(v, loss, inv, M)),
    ]
    bounds = [(0.0, c) for c in cap] + [(None, None)]

    # initial value: a feasible point ordered by cooling efficiency
    u0 = np.minimum(cap, B_E / max(b_cool.sum(), 1e-12) * np.ones(M))
    scale = B_E / max(u0 @ b_cool, 1e-12)
    u0 = np.minimum(cap, u0 * scale * 1.05)
    t0 = float(np.quantile(loss @ u0, beta))
    v0 = np.concatenate([u0, [t0]])

    r = minimize(obj, v0, jac=obj_grad, bounds=bounds, constraints=cons,
                 method="SLSQP",
                 options=dict(maxiter=400, ftol=1e-12, disp=verbose))
    u = np.clip(r.x[:M], 0, cap)
    t = r.x[M]
    return dict(u=u, t=t, cost=obj(r.x), cvar=cvar(u, t),
                neutral=float(u @ b_cool), ok=r.success, msg=r.message,
                nit=r.nit, infeasible=False)


def min_cvar(loss, b_cool, cap, B_E, beta, verbose=False):
    """The minimum-attainable-CVaR subproblem: satisfy neutrality and capacity, ignore cost, only minimise risk.
    
    Two uses:
    (a) feasibility precheck - if this value already exceeds C_bar the portfolio problem is infeasible, return,
    without letting SLSQP run 400 iterations and return a meaningless solution (script 26 found the
    returned solution at rho_c = 0.30 has CVaR 2853.6, 36x the constraint);
    (b) it is itself the portfolio-level form of theorem 6's attainability ceiling: correlation cannot be
    removed by siting and neutrality forces a minimum total exposure, so there is an impassable risk floor."""
    K, M = loss.shape
    inv = 1.0 / ((1.0 - beta) * K)

    def cv(v):
        u, t = v[:M], v[M]
        return t + inv * np.sum(np.maximum(loss @ u - t, 0.0))

    def cv_grad(v):
        u, t = v[:M], v[M]
        act = (loss @ u - t > 0).astype(float)
        return np.concatenate([inv * (act @ loss), [1.0 - inv * act.sum()]])

    cons = [dict(type="ineq",
                 fun=lambda v: float(v[:M] @ b_cool - B_E),
                 jac=lambda v: np.concatenate([b_cool, [0.0]]))]
    bounds = [(0.0, c) for c in cap] + [(None, None)]

    # initial value: prefer the low marginal-hazard side (each cell's mean loss as proxy)
    pm = loss.mean(axis=0)
    order = np.argsort(pm)
    u0 = np.zeros(M)
    need = B_E
    for i in order:
        take = min(cap[i], need / max(b_cool[i], 1e-12))
        u0[i] = take
        need -= take * b_cool[i]
        if need <= 1e-12:
            break
    t0 = float(np.quantile(loss @ u0, beta))
    v0 = np.concatenate([u0, [t0]])

    r = minimize(cv, v0, jac=cv_grad, bounds=bounds, constraints=cons,
                 method="SLSQP", options=dict(maxiter=300, ftol=1e-10,
                                              disp=verbose))
    u = np.clip(r.x[:M], 0, cap)
    return dict(u=u, cvar=cv(r.x), neutral=float(u @ b_cool),
                ok=r.success, nit=r.nit, msg=r.message)


def _cvar_jac(v, loss, inv, M):
    u = v[:M]; t = v[M]
    ex = loss @ u - t
    act = (ex > 0).astype(float)
    # d/du of -CVaR  = -inv * sum_k act_k * loss_k
    gu = -inv * (act @ loss)
    gt = -(1.0 - inv * act.sum())
    return np.concatenate([gu, [gt]])


# ============================================================ validation
def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("24 — G8 最小可运行版本：情景化 CVaR 的空间显式组合求解器")
    say("=" * 78)
    say()
    say("为何不用文档 §4.3 的闭式方案：Meff 实测 2-8（脚本 18），定理 2 的")
    say("Berry-Esseen 界按 Meff^(-1/2) 算得 0.35-0.70，闭式高斯近似无法支撑")
    say("95% 分位数。改用定理 1 的变分表示，对采样情景精确。")
    say()

    # ---- baseline settings ----
    N = 24                      # 24 x 24 = 576 cells
    CELL = 16.0                 # km, matching the project scale (script 19)
    xy = build_grid(N, CELL)
    M = len(xy)
    K = 3000                    # number of scenarios

    ELL, NU = 26.0, 2.0         # script 03's drought fit
    RHO_C = 0.149               # script 17's Czech 16.5 km value
    DELTA = 1.0                 # cooling-loss coefficient, normalised
    BETA = 0.95

    # spatial heterogeneity: a homogeneous domain degenerates (uniform deployment is optimal, the risk constraint inactive),
    # so the hazard has a gradient in x and the cost a gradient in y; siting then has a real trade-off:
    # the low-hazard side has less risk but higher cost, and the optimisation must weigh the two.
    gx = xy[:, 0] / xy[:, 0].max()
    gy = xy[:, 1] / xy[:, 1].max()
    P_REV = 0.10 + 0.40 * gx            # 0.10 -> 0.50
    cost_u = 0.6 + 1.2 * gy             # 0.6 -> 1.8
    b_cool = np.full(M, 1.0)
    GAMMA = 2.0                         # cost curvature (strictly convex)
    cap = np.full(M, 1.0)
    B_E = 0.25 * M                      # cumulative warming to be offset

    say(f"设定：{N}x{N}={M} 格点，{CELL:.0f} km 格距，{K} 情景")
    say(f"      ell={ELL:.0f} km, nu={NU}, rho_c={RHO_C}, beta={BETA}")
    say(f"      危险率沿 x 梯度 {P_REV.min():.2f}-{P_REV.max():.2f}，"
        f"成本沿 y 梯度 {cost_u.min():.1f}-{cost_u.max():.1f}")
    say(f"      中性需求 B_E={B_E:.0f}（总容量 {M}）")
    say()
    say("异质性是必需的：同质域下均匀部署即最优，风险约束恒松弛，")
    say("G8 退化为平凡问题——这是第一版的设计缺陷，已修正。")
    say()

    # ---- tier-3 validation: static limit ----
    say("-" * 78)
    say("验证一：静态极限（§4.7 第 3 层）")
    say("-" * 78)
    say("令 rho_c=0、ell->0，则格点独立，CVaR 应趋近独立情形的解析值。")
    loss_ind, C_ind = sample_losses(xy, ell=0.5, nu=NU, rho_c=0.0,
                                    p_rev=P_REV, delta=DELTA, K=K)
    off = C_ind[np.triu_indices(M, 1)]
    say(f"  相关矩阵非对角元：均值 {off.mean():.5f}  最大 {off.max():.5f}")
    u_all = np.full(M, 1.0)
    tot = loss_ind @ u_all
    mu_ana = np.sum(P_REV) * DELTA
    sd_ana = np.sqrt(np.sum(P_REV * (1 - P_REV))) * DELTA
    meff_ind = meff_empirical(loss_ind, u_all)
    say(f"  全部署总损失：实测均值 {tot.mean():.2f}  解析 {mu_ana:.2f}"
        f"   相对差 {abs(tot.mean()/mu_ana-1)*100:.2f}%")
    say(f"                实测标准差 {tot.std(ddof=1):.2f}  解析 {sd_ana:.2f}"
        f"   相对差 {abs(tot.std(ddof=1)/sd_ana-1)*100:.2f}%")
    say(f"  实测 Meff = {meff_ind:.1f}（独立应为 M = {M}，"
        f"相对差 {abs(meff_ind/M-1)*100:.1f}%）")
    cv_emp = np.mean(tot[tot >= np.quantile(tot, BETA)])
    cv_ana = mu_ana + sd_ana * norm.pdf(norm.ppf(BETA)) / (1 - BETA)
    say(f"  CVaR_0.95：情景法 {cv_emp:.2f}  高斯解析 {cv_ana:.2f}"
        f"   相对差 {abs(cv_emp/cv_ana-1)*100:.2f}%")
    say("  （独立且 M=576 时 CLT 适用，两者应吻合——这是对情景法本身的校验）")
    say()

    # ---- common-shock case ----
    say("-" * 78)
    say("验证二：加入共同冲击后 Meff 是否落在 1/rho_c")
    say("-" * 78)
    loss, C = sample_losses(xy, ELL, NU, RHO_C, P_REV, DELTA, K)
    tot = loss @ u_all
    meff_emp = meff_empirical(loss, u_all)
    sd_indep = np.sqrt(np.sum(P_REV * (1 - P_REV))) * DELTA
    say(f"  实测 Meff = {meff_emp:.2f}   1/rho_c = {1/RHO_C:.2f}")
    say(f"  独立时应为 M = {M}；实际降至 {meff_emp:.1f}"
        f"（降 {M/meff_emp:.0f} 倍）")
    say(f"  聚合标准差：相关 {tot.std(ddof=1):.2f} 对独立 {sd_indep:.2f}"
        f"  = {tot.std(ddof=1)/sd_indep:.2f} 倍")
    say()

    # ---- solve the portfolio problem ----
    say("-" * 78)
    say("求解组合问题（式 19-22）")
    say("-" * 78)
    cvar_all = np.mean(tot[tot >= np.quantile(tot, BETA)])
    mc0 = min_cvar(loss, b_cool, cap, B_E, BETA)
    say(f"  全部署的 CVaR_0.95 = {cvar_all:.1f}")
    say(f"  最小可达 CVaR     = {mc0['cvar']:.1f}（满足中性的风险下界）")
    say(f"  风险上限按该下界的倍数设定，确保可行且逐步咬住")
    say()
    say(f"{'C_bar':>10}{'/下界':>8}{'成功':>6}{'迭代':>6}{'成本':>11}"
        f"{'部署量':>10}{'中性':>9}{'CVaR':>10}")
    say("-" * 72)
    rows = []
    for mult in (3.00, 2.00, 1.50, 1.20, 1.05):
        C_bar = mult * mc0["cvar"]
        r = solve_portfolio(loss, b_cool, cost_u, GAMMA, cap, B_E, BETA, C_bar)
        rows.append((mult, C_bar, r))
        cost_s = f"{r['cost']:.2f}" if r["ok"] else "不可行"
        say(f"{C_bar:>10.1f}{mult:>8.2f}{('是' if r['ok'] else '否'):>6}"
            f"{r['nit']:>6}{cost_s:>11}{r['u'].sum():>10.1f}"
            f"{r['neutral']:>9.1f}{r['cvar']:>10.1f}")
    say()
    say("  中性约束要求 >= " + f"{B_E:.0f}；CVaR 须 <= C_bar。")
    # only use feasible rows for statistics: infeasible-row cost is NaN and would corrupt max/min
    ok_rows = [(m, cb, r) for m, cb, r in rows if r["ok"]]
    costs = [r["cost"] for _, _, r in ok_rows]
    n_infeas = len(rows) - len(ok_rows)
    if n_infeas:
        say(f"  {n_infeas} 行不可行（最小可达 CVaR 超过该 C_bar），已排除在统计外。")
    if len(costs) >= 2 and max(costs) - min(costs) > 1e-6 * max(abs(min(costs)), 1.0):
        say(f"  可行范围内，成本随风险上限收紧由 {costs[0]:.2f} 升到 {costs[-1]:.2f}"
            f"（{costs[-1]/costs[0]:.2f} 倍），故风险的影子价格为正，")
        say("  符合推论 3 的 KKT 结构（式 23 中 lambda_R >= 0）。")
    else:
        say("  成本在各风险上限下不变，说明 CVaR 约束全程松弛、仅中性约束起作用。")
        say("  此时风险的影子价格为零，须收紧 C_bar 才能让风险约束进入最优性条件。")
    say()

    # ---- sensitivity to rho_c ----
    say("-" * 78)
    say("对 rho_c 的敏感性（跨措施 rho_ij 不可估，故须扫参数）")
    say("-" * 78)
    say()
    say("用固定 C_bar 扫 rho_c 是错的：脚本 26 查出 rho_c >= 0.149 时")
    say("最小可达 CVaR 已超过固定上限，可行域为空，SLSQP 跑满 400 次迭代后")
    say("返回的解 CVaR 高达 2853.6（约束值 79.8），若填进表格会得出错误结论。")
    say()
    say("改为对每个 rho_c 报告【最小可达 CVaR】（可行性边界，对应定理 6 的")
    say("可达性上限），再在相对该边界的比例处设 C_bar，使各 rho_c 都在自己")
    say("的可行域内比较。")
    say()
    say(f"{'rho_c':>8}{'Meff':>8}{'全部署CVaR':>12}{'最小可达CVaR':>14}"
        f"{'C_bar(1.1x)':>12}{'达标成本':>11}{'倍数':>8}")
    say("-" * 74)
    base_cost = None
    sens = []
    for rc in (0.0, 0.05, 0.149, 0.30, 0.49):
        lo, _ = sample_losses(xy, ELL, NU, rc, P_REV, DELTA, K)
        t_ = lo @ u_all
        me = meff_empirical(lo, u_all)
        cv_all_rc = float(np.mean(t_[t_ >= np.quantile(t_, BETA)]))
        mc = min_cvar(lo, b_cool, cap, B_E, BETA)
        C_rc = 1.10 * mc["cvar"]          # relative to each one's own boundary, to stay feasible and binding
        r = solve_portfolio(lo, b_cool, cost_u, GAMMA, cap, B_E, BETA, C_rc)
        if base_cost is None and r["ok"]:
            base_cost = r["cost"]
        mult = (r["cost"] / base_cost) if (base_cost and r["ok"]) else np.nan
        sens.append((rc, me, mc["cvar"], C_rc, r))
        cost_s = f"{r['cost']:.2f}" if r["ok"] else "不可行"
        mult_s = f"{mult:.2f}" if np.isfinite(mult) else "—"
        say(f"{rc:>8.3f}{me:>8.1f}{cv_all_rc:>12.1f}{mc['cvar']:>14.1f}"
            f"{C_rc:>12.1f}{cost_s:>11}{mult_s:>8}")
    say()

    mcs = [s[2] for s in sens]
    say(f"  最小可达 CVaR 随 rho_c 由 {mcs[0]:.1f} 升到 {mcs[-1]:.1f}"
        f"（{mcs[-1]/mcs[0]:.2f} 倍）。")
    say("  这是本节的主要结果：相关性无法靠选址消除，而中性约束强制了最低")
    say("  总暴露，两者冲突使风险存在不可逾越的下界。固定风险上限在高 rho_c")
    say("  下根本无解——这正是定理 6 可达性上限在组合层面的体现。")
    say()
    ok_costs = [(s[0], s[4]["cost"]) for s in sens if s[4]["ok"]]
    if len(ok_costs) >= 2:
        say(f"  各自可行域内（C_bar = 1.1 x 边界）的达标成本："
            f"rho_c={ok_costs[0][0]:.3f} 时 {ok_costs[0][1]:.2f}，"
            f"rho_c={ok_costs[-1][0]:.3f} 时 {ok_costs[-1][1]:.2f}。")
        say("  注意此处 C_bar 随 rho_c 一同放宽，故成本倍数不可直接读作")
        say("  「相关性的代价」——代价体现在边界本身的上移，不在成本列。")

    with open(f"{OUT}/summary_24.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_24.txt")


if __name__ == "__main__":
    main()
