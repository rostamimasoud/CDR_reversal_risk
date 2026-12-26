"""96 - Sec. 4.3 decomposition: solve the CVaR portfolio problem by spatial-cluster decomposition (the dual form of Benders, Dantzig-Wolfe column generation).

Problem (as 90): min sum c r (u/r)^gamma / gamma s.t. sum u b >= B_E, CVaR_beta(L u) <= C_bar, 0 <= u <= 1. Master problem (linear program, HiGHS): each cluster takes a convex combination lambda_c^j of its existing deployments (columns) u_c^j, cost sum lambda f(u^j), neutrality sum lambda (b u^j) >= B_E, CVaR in the Rockafellar-Uryasev form (t, z_k, K + 1 variables), sum_j lambda_c^j = 1. Pricing subproblem: given the master dual prices pi (neutrality), mu_k (scenarios), eta_c (convexity), minimise f(u) - pi b u + sum_k mu_k l_k u - eta_c within cluster c, separable by cell, closed form u_i = r [(pi b_i - sum_k mu_k l_ki)/c_i]^(1/(gamma-1)) clipped to [0, 1]; columns with negative reduced cost are added until none remain. Clustering: k-means (k = 12) on the leading 12 eigenvectors of the latent correlation matrix. The initial master may be infeasible, so the CVaR constraint carries a penalised slack that vanishes on convergence. Test: compare cost and deployment with 90's direct solver (OSQP successive quadratic approximation) on the same scenario matrix."""
import time
import importlib.util as ilu
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.cluster.vq import kmeans2


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
SUMMARY = "out/summary_96.txt"
NCL, BIGM = 12, 1e5


def price(b, Lmat, cvec, pi, mu):
    g = pi * b - mu @ Lmat                                        # (n,)
    u = np.where(g > 0, m90.REF * (np.maximum(g, 0) / cvec) ** (1 / (m90.GAMMA - 1)), 0.0)
    return np.clip(u, 0, 1)


def fcost(u, cvec):
    return float((cvec * m90.REF * (u / m90.REF) ** m90.GAMMA / m90.GAMMA).sum())


def decompose(Lmat, b, cvec, B_E, C_bar, labels, max_iter=400, tol=1e-6):
    """Lmat: (K, n) per-variable scenario loss (soil-carbon columns 0); labels: the cluster of each variable."""
    K, n = Lmat.shape
    inv = 1 / ((1 - m90.BETA) * K)
    ncl = labels.max() + 1
    cols = []                                                     # (cluster, u vector)
    for c in range(ncl):
        mk = labels == c
        for frac in (0.0, 1.0):
            u = np.zeros(n)
            u[mk] = frac
            cols.append((c, u))
    hist = []
    for it in range(max_iter):
        J = len(cols)
        U = np.stack([u for _, u in cols], 1)                     # (n, J)
        cost = np.array([fcost(u, cvec) for _, u in cols])
        # variables: lambda (J), t, z (K), s (CVaR slack)
        nv = J + 1 + K + 1
        cobj = np.r_[cost, 0.0, np.zeros(K), BIGM]
        A_neu = np.r_[-(b @ U), 0.0, np.zeros(K), 0.0][None]
        A_cv = np.r_[np.zeros(J), 1.0, np.full(K, inv), -1.0][None]
        A_sc = sparse.hstack([sparse.csr_matrix(Lmat @ U), -sparse.csr_matrix(np.ones((K, 1))), -sparse.identity(K), sparse.csr_matrix((K, 1))])
        A_ub = sparse.vstack([sparse.csr_matrix(A_neu), sparse.csr_matrix(A_cv), A_sc], format="csr")
        b_ub = np.r_[-B_E, C_bar, np.zeros(K)]
        A_eq = np.zeros((ncl, nv))
        for j, (c, _) in enumerate(cols):
            A_eq[c, j] = 1.0
        bnds = [(0, None)] * J + [(None, None)] + [(0, None)] * K + [(0, None)]
        r = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(ncl), bounds=bnds, method="highs")
        if not r.success:
            return dict(ok=False, msg=r.message)
        y = -r.ineqlin.marginals                                  # the dual of a '<=' constraint is >= 0
        pi, mu = y[0], y[2:]
        eta = r.eqlin.marginals
        u_new = price(b, Lmat, cvec, pi, mu)
        added = 0
        for c in range(ncl):
            mk = labels == c
            uc = np.where(mk, u_new, 0.0)
            red = fcost(uc, cvec) - pi * (b @ uc) + mu @ (Lmat @ uc) - eta[c]
            if red < -tol * max(1.0, abs(r.fun)):
                cols.append((c, uc))
                added += 1
        lam = r.x[:J]
        hist.append((it, r.fun, r.x[-1], added, J))
        if added == 0:
            break
    u = U @ lam
    return dict(ok=True, u=u, obj=r.fun, cost=fcost(u, cvec), slack=r.x[-1], iters=len(hist), cols=len(cols), hist=hist)


def main():
    tables = {0.9: m88.transfer_table(0.9)}
    md = m90.Model("ssp370", 1.0)
    M = md.M
    Cf, Co = md.corr(0.9, True, tables)
    Ls = md.loss(Cf, Co)
    w, V = np.linalg.eigh(Cf)
    emb = V[:, -12:] * np.sqrt(np.clip(w[-12:], 0, None))
    _, lab = kmeans2(emb, NCL, minit="++", seed=96)
    bf = md.binf - Ls.mean(0)
    B_E = 0.25 * M * md.binf
    C_bar = 1.2 * m90.min_cvar(Ls, bf, md.bs, B_E, both=False)
    L = ["=" * 78, "96 — 按聚类分解求解（Dantzig–Wolfe 列生成）vs 直接求解（太平洋三州，φ = 0.9 + σ，SSP3-7.0）", "=" * 78,
         f"聚类 {NCL} 个（潜在相关矩阵前 12 个特征向量上的 k-means），各聚类格点数 " + "、".join(str(int((lab == c).sum())) for c in range(NCL)), ""]
    for nm, both in (("只造林", False), ("两措施", True)):
        if both:
            Lmat = np.hstack([Ls, np.zeros_like(Ls)])
            b = np.r_[bf, md.bs]
            cvec = np.r_[np.full(M, m90.COST_IPCC["forest"]), np.full(M, m90.COST_IPCC["soil"])]
            labels = np.r_[lab, lab]
        else:
            Lmat, b, cvec, labels = Ls, bf, np.full(M, m90.COST_IPCC["forest"]), lab
        t0 = time.time()
        dec = decompose(Lmat, b, cvec, B_E, C_bar, labels)
        t_dec = (time.time() - t0) / 60
        t0 = time.time()
        dirr = m90.solve(Ls, bf, md.bs, m90.COST_IPCC, B_E, C_bar, both=both)
        t_dir = (time.time() - t0) / 60
        if not dec["ok"]:
            L.append(f"  {nm}：分解求解失败 {dec['msg']}")
            continue
        ud = dec["u"]
        udir = np.r_[dirr["uf"], dirr["us"]] if both else dirr["uf"]
        cv = lambda u: (lambda La: np.sort(La)[int(m90.BETA * len(La)):].mean())(Lmat @ u)
        L += [f"{nm}",
              f"  分解：{dec['iters']} 轮，{dec['cols']} 列，{t_dec:.1f} 分钟；主问题目标 {dec['obj']:.0f}，组合后成本 {dec['cost']:.0f}，"
              f"CVaR 松弛 {dec['slack']:.2e}；中性 {b @ ud / B_E:.3f}，CVaR/上限 {cv(ud) / C_bar:.3f}",
              f"  直接（OSQP 逐次二次近似）：{t_dir:.1f} 分钟，{dirr['status']}，成本 {dirr['cost']:.0f}；中性 {b @ udir / B_E:.3f}，CVaR/上限 {cv(udir) / C_bar:.3f}",
              f"  两种解的部署：相关 {np.corrcoef(ud, udir)[0, 1]:.3f}，总量 {ud.sum():.1f} vs {udir.sum():.1f}；成本差 {(dec['cost'] / dirr['cost'] - 1) * 100:+.2f}%", ""]
        print("\n".join(L[-5:]), flush=True)
    L += ["读法",
          "  · 子问题对格点可分且有闭式解，主问题只有「列数 + 情景数」个变量，规模随格点数线性增长",
          "  · 列的凸组合使主问题目标高估成本（f 凸），收敛时与组合后成本、直接解的成本一致"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
