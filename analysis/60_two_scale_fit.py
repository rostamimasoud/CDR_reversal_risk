"""60 - the two-scale correlation model: replace the "common year effect" with a long-range spatial component and test it against the rho_c(D) curve.

Background (script 59): the regional rho_c falls with the coverage radius D, d ln rho_c / d ln D = -0.34 ... -1.0, so the "common year shock" is a spatial field with scale, not a regional constant.

Model (on the standardised cell residual z(s,t) = (r - time mean)/sigma(s), i.e. the pairwise correlation; the variance-weighted rho_c mixes in the uneven cell variance, see 59's rho_pair note): rho_tilde(d) = a1 M_nu1(d/l1) + a2 M_nu2(d/l2) for d > 0, rho_tilde(0) = 1, nugget = 1 - a1 - a2; rho_tilde(d) is estimated by the binned mean product of standardised pairs. rho_bar(D) within radius D is the mean of pairwise rho_tilde, the same definition as 59's rho_pair, directly comparable.

Comparison model (the project's current structure): rho_tilde(d) = a1 M_nu1(d/l1) + c, c a regional-constant common shock.

Tests: (1) fit both in log-distance bins and compare residual sums of squares and AIC; (2) within a radius D of random centres, compute the observed rho_c(D) and the model prediction on the same real cells (variance-weighted), the prediction excluded from the fit, an independent check. (The first version used a uniform two-point prediction inside the disk, which overestimates the pair distance when forest is clustered; abandoned.)
Data: 1/6 deg (about 16 km), 2001-2022, the same definition as 59's main table."""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

_s = ilu.spec_from_file_location("m59", "59_global_correlation.py")
m59 = ilu.module_from_spec(_s)
_s.loader.exec_module(m59)
matern = m59.e7.matern_corr

SUMMARY = "out/summary_60.txt"
TABLE = "out/wu/two_scale_fit.csv"
R_EARTH = m59.R_EARTH
EDGES = np.geomspace(12, 6000, 31)              # km, log bins
N_RANDOM = 2_000_000                            # region-wide random pairs (covering long distances)
N_ANCHOR, PER_BIN, SHORT_MAX = 3000, 8, 400.0   # anchor-neighbourhood stratified pairs (covering short distances)
NUS = (0.5, 1.0, 1.5)
RADII = m59.RADII
rng = np.random.default_rng(60)


def gc_km(P, I, J):
    return 2 * R_EARTH * np.arcsin(np.clip(np.linalg.norm(P[I] - P[J], axis=1) / 2, 0, 1))


def sample_pairs(la, lo):
    """Region-wide random pairs plus anchor-neighbourhood stratified pairs; return I, J, distance km."""
    from scipy.spatial import cKDTree
    M = len(la)
    P = m59.xyz(la, lo)
    I = rng.integers(0, M, N_RANDOM); J = rng.integers(0, M, N_RANDOM)
    k = I != J
    I, J = I[k], J[k]
    D = gc_km(P, I, J)
    tree = cKDTree(P)
    anc = rng.choice(M, min(N_ANCHOR, M), replace=False)
    rad = 2 * np.sin(SHORT_MAX / R_EARTH / 2)
    si, sj, sd = [], [], []
    for a, nb in zip(anc, tree.query_ball_point(P[anc], rad)):
        nb = np.asarray([b for b in nb if b != a])
        if nb.size == 0:
            continue
        d = gc_km(P, np.full(nb.size, a), nb)
        bi = np.digitize(d, EDGES) - 1
        for b in np.unique(bi[bi >= 0]):
            s = np.where(bi == b)[0]
            s = rng.choice(s, min(PER_BIN, s.size), replace=False)
            si.append(np.full(s.size, a)); sj.append(nb[s]); sd.append(d[s])
    return (np.concatenate([I] + si), np.concatenate([J] + sj), np.concatenate([D] + sd))


def binned_rho(R, I, J, D):
    """The binned weighted correlation rho_tilde(d) = sum cov_ij / sum sqrt(v_i v_j), with standard error and pair count.
    Under the stationary assumption cov_ij = rho(d) sqrt(v_i v_j) this is the ratio estimator of rho(d), and geo_check's
    prediction uses the same weighting, so the two are consistent. (The first version used mean cov / mean var,
    double-weighting against the prediction's sqrt(v_i v_j) and, with highly skewed cell variance, pulling the prediction
    down to 1/2-1/3 of the observed; fixed.)"""
    T = R.shape[0]
    v = np.var(R, axis=0, ddof=1)
    c = np.empty(len(I))
    for s in range(0, len(I), 400_000):
        e = slice(s, s + 400_000)
        c[e] = np.sum(R[:, I[e]] * R[:, J[e]], axis=0) / (T - 1)
    w = np.sqrt(v[I] * v[J])
    idx = np.digitize(D, EDGES) - 1
    lag, rho, se, n = [], [], [], []
    for b in range(len(EDGES) - 1):
        s = idx == b
        if s.sum() >= 300:
            r = c[s].sum() / w[s].sum()
            lag.append(np.exp(np.mean(np.log(D[s])))); rho.append(r)
            se.append(np.sqrt(np.sum((c[s] - r * w[s]) ** 2)) / w[s].sum()); n.append(int(s.sum()))
    return np.array(lag), np.array(rho), np.array(se), np.array(n)


def model(d, th, kind, nus):
    if kind == "two":
        a1, l1, a2, l2 = th
        return a1 * matern(d, l1, nus[0]) + a2 * matern(d, l2, nus[1])
    a1, l1, c = th
    return a1 * matern(d, l1, nus[0]) + c


def fit(lag, rho, se, kind):
    best = None
    grid = [(n1, n2) for n1 in NUS for n2 in NUS] if kind == "two" else [(n1, None) for n1 in NUS]
    w = 1 / np.maximum(se, 1e-6 * np.abs(rho).max())
    for nus in grid:
        if kind == "two":
            x0s = [[0.3, 20, 0.05, 800], [0.1, 40, 0.1, 2000], [0.5, 10, 0.02, 400]]
            lb, ub = [0, 2, 0, 100], [1, 300, 1, 30000]
        else:
            x0s = [[0.3, 20, 0.01], [0.1, 60, 0.03]]
            lb, ub = [0, 2, -0.2], [1, 3000, 1]
        for x0 in x0s:
            def res(th):
                r = (model(lag, th, kind, nus) - rho) * w
                if kind == "two":                     # a1 + a2 ≤ 1，ℓ2 ≥ 3ℓ1
                    r = np.r_[r, 1e3 * max(th[0] + th[2] - 1, 0), 1e3 * max(3 * th[1] - th[3], 0)]
                return r
            try:
                r = least_squares(res, x0, bounds=(lb, ub), max_nfev=20000)
            except Exception:
                continue
            rss = float(np.sum(r.fun[:len(lag)] ** 2))
            if best is None or rss < best["rss"]:
                best = dict(kind=kind, nus=nus, th=r.x, rss=rss)
    k = 4 if kind == "two" else 3
    best["aic"] = len(lag) * np.log(best["rss"] / len(lag)) + 2 * k
    return best


def geo_check(R, la, lo, fits, n_center=40, max_sub=1500):
    """Compare the observed rho_c(D) with the model prediction on the same random centres and real forest cells.
    Predicted rho_c = sum_{i!=j} rho_tilde(d_ij) sqrt(v_i v_j) / ((m-1) sum v_i), v the cell residual variance,
    the same definition as the observed var_year/var_cell (finite-sample term removed). With more cells than max_sub a random subset is used."""
    from scipy.spatial import cKDTree
    P = m59.xyz(la, lo)
    tree = cKDTree(P)
    v = np.var(R, axis=0, ddof=1)
    dg = np.geomspace(0.05, 9000, 4000)
    tabs = [model(dg, f["th"], f["kind"], f["nus"]) for f in fits]
    cen = rng.choice(len(la), min(n_center, len(la)), replace=False)
    out = {}
    for D in RADII[1:]:
        rad = 2 * np.sin(D / R_EARTH / 2)
        o, p = [], [[] for _ in fits]
        for nb in tree.query_ball_point(P[cen], rad):
            if len(nb) < 50:
                continue
            nb = np.asarray(nb)
            o.append(m59.decompose(R[:, nb])[3])
            s = nb if nb.size <= max_sub else rng.choice(nb, max_sub, replace=False)
            Q = P[s]
            d = 2 * R_EARTH * np.arcsin(np.clip(np.sqrt(np.maximum(
                2 - 2 * Q @ Q.T, 0)) / 2, 0, 1))
            w = np.sqrt(np.outer(v[s], v[s]))
            np.fill_diagonal(w, 0)
            for k, tb in enumerate(tabs):
                rho = np.interp(np.log(np.maximum(d, 0.05)), np.log(dg), tb)
                p[k].append(float((rho * w).sum() / ((len(s) - 1) * v[s].sum())))
        out[D] = (np.median(o) if len(o) >= 10 else np.nan,
                  *[np.median(x) if len(x) >= 10 else np.nan for x in p])
    return out


def predict_rhoc(f, D, n=200_000):
    """Monte Carlo of the uniform two-point disk distance: rho_c(D) = E[rho_tilde(|x - y|)]."""
    r = D * np.sqrt(rng.random((2, n))); t = 2 * np.pi * rng.random((2, n))
    d = np.hypot(r[0] * np.cos(t[0]) - r[1] * np.cos(t[1]), r[0] * np.sin(t[0]) - r[1] * np.sin(t[1]))
    return float(np.mean(model(np.maximum(d, 1e-3), f["th"], f["kind"], f["nus"])))


def main():
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    rows, L = [], ["=" * 78, "60 — 两尺度相关模型拟合与 ρ̄(D) 独立检验（1/6°，2001–2022）", "=" * 78, ""]
    for cn, cf in m59.CONTINENTS.items():
        for b, bn in [(0, "全部林地")] + list(m59.FOREST_BIOMES.items()):
            mk = cf(lo2, la2) & forest & ((bio == b) if b else True)
            r = rate[:, mk]
            ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
            if ok.sum() < 1000:
                continue
            r, la, lo = r[:, ok], la2[mk][ok], lo2[mk][ok]
            R = r - r.mean(0, keepdims=True)
            R = R / R.std(0, ddof=1)        # standardise: the fit is the pairwise correlation (rho_bar), separate from the marginal variance
            I, J, D = sample_pairs(la, lo)
            lag, rho, se, n = binned_rho(R, I, J, D)
            f2, f1 = fit(lag, rho, se, "two"), fit(lag, rho, se, "one")
            a1, l1, a2, l2 = f2["th"]
            row = dict(continent=cn, biome=bn, M=int(ok.sum()), a1=a1, l1=l1, nu1=f2["nus"][0],
                       a2=a2, l2=l2, nu2=f2["nus"][1], nugget=1 - a1 - a2,
                       dAIC=f1["aic"] - f2["aic"], c_one=f1["th"][2], l1_one=f1["th"][1])
            gc = geo_check(R, la, lo, (f2, f1))
            for Dk, (ob, p2, p1) in gc.items():
                row[f"obs_{Dk}"], row[f"pred2_{Dk}"], row[f"pred1_{Dk}"] = ob, p2, p1
            for d0 in (20, 100, 500, 2000):
                j = np.argmin(np.abs(np.log(lag / d0)))
                row[f"emp_{d0}"] = rho[j]
            rows.append(row)
            print(f"{cn:6s} {bn:8s} M={row['M']:6d}  a1={a1:.3f} ℓ1={l1:6.1f} ν1={f2['nus'][0]}"
                  f"  a2={a2:.4f} ℓ2={l2:7.0f} ν2={f2['nus'][1]}  ΔAIC={row['dAIC']:6.1f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE, index=False, encoding="utf-8-sig")

    L.append("一　参数（ρ̃ 为标准化后的两两相关；块金 = 1 − a1 − a2；ΔAIC = AIC(短程+常数) − AIC(两尺度)，> 10 即两尺度显著更好）")
    L.append(f"{'大区':6s} {'生物群区':8s} {'格点':>6s} {'a1':>6s} {'ℓ1 km':>6s} {'a2':>7s} {'ℓ2 km':>7s} {'ν2':>4s}"
             f" {'块金':>5s} {'ΔAIC':>7s}   经验 ρ̃：20 / 100 / 500 / 2000 km")
    for _, r in df.iterrows():
        L.append(f"{r.continent:6s} {r.biome:8s} {r.M:6d} {r.a1:6.3f} {r.l1:6.1f} {r.a2:7.4f} {r.l2:7.0f} {r.nu2:4.1f}"
                 f" {r.nugget*100:4.0f}% {r.dAIC:7.1f}   {r.emp_20:.3f} / {r.emp_100:.4f} / {r.emp_500:.4f} / {r.emp_2000:+.4f}")
    v = df.dropna(subset=[f"obs_{RADII[-1]}"])
    L += ["", "二　独立检验：同一批随机中心、同一批真实林地格点上，实测 ρ̄(D) 对模型预测（40 个中心的中位数）",
          f"{'大区':6s} {'生物群区':8s} {'模型':6s} " + " ".join(f"{D:>8d}" for D in RADII[1:])]
    e2, e1 = [], []
    for _, r in v.iterrows():
        for tag, key in (("实测", "obs"), ("两尺度", "pred2"), ("短程+常数", "pred1")):
            L.append(f"{r.continent:6s} {r.biome:8s} {tag:6s} " + " ".join(f"{r[f'{key}_{D}']:8.4f}" for D in RADII[1:]))
        for D in RADII[1:]:
            if r[f"obs_{D}"] > 0:
                e2.append(np.log(r[f"pred2_{D}"] / r[f"obs_{D}"])); e1.append(np.log(max(r[f"pred1_{D}"], 1e-6) / r[f"obs_{D}"]))
        L.append("")
    e2, e1 = np.array(e2), np.array(e1)
    L += [f"预测 / 实测 的对数误差（100–2000 km，全部区域）：两尺度 中位 {np.median(e2):+.2f}，"
          f"绝对值中位 {np.median(np.abs(e2)):.2f}（倍数 {np.exp(np.median(np.abs(e2))):.2f}）；"
          f"短程+常数 中位 {np.median(e1):+.2f}，绝对值中位 {np.median(np.abs(e1)):.2f}（倍数 {np.exp(np.median(np.abs(e1))):.2f}）",
          "",
          "读法",
          "  · a2、ℓ2 是长程分量：组合覆盖半径 D ≪ ℓ2 时它表现为「共同年份冲击」，D ≫ ℓ2 时被分散掉",
          "  · 1/ρ̄(D) 是半径 D 内等权组合的分散化地板；ρ̄(D) 随 D 的下降由 ℓ2 决定",
          "  · 预测与实测用同一批格点（标准化后等权），差异来自相关函数本身（含非平稳），不来自几何"]
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
