"""69 - the numbers needed by rem:beta-floor and the report "buffer = 1.74x the mean", recomputed with the latent-scale two-scale correlation.

The original numbers came from 31/32 (24x24 cells, 16 km, rho_c = 0.149 + Matern(26 km)). 67 replaced the correlation with a latent-scale two-scale fit (tetrachoric inversion + bias correction) and recomputed the portfolio, but did not output the quantities rem needs: the mean, minimum and no-reversal values of the delivered cooling; alpha^risk/alpha (= mean delivered cooling / its (1-beta) quantile) at beta = 0.50 / 0.75 / 0.90 / 0.95 / 0.99; and the multiple by which the compensation ratio changes at beta = 0.95 when the correlation rises from zero to the fitted value with the deployment fixed.

This script does not change 66/67, reuses 66's portfolio function with the same settings (hazard 0.10 to 0.50, cost falling in x, B_E = 0.25 M Psi(T_H), CVaR ceiling = 1.2 x the minimum, beta = 0.95, K = 3000), 24x24 cells. Main example Europe (the same region as the original Czech rho_c = 0.149), North America and Oceania for the range.

Sensitivity: with the optimal deployment u fixed under the European latent correlation, the same standard normals (common random numbers) are used while the correlation changes: independent -> 66's observed-scale fit -> latent-scale fit -> the Oceania latent fit (the strongest in 67)."""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.stats import norm

SUMMARY = "out/summary_69.txt"
SIDE, SEED = 24, 69
BETAS = (0.50, 0.75, 0.90, 0.95, 0.99)


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")

if __import__("os").environ.get("PSI_FEEDBACK", "1") != "0":    # same as the base paper's default climate model (with carbon-climate feedback)
    __import__("psi_feedback").patch(m66)
LAT = pd.read_csv("out/wu/latent_two_scale.csv", encoding="utf-8-sig").set_index("continent")
latent = lambda cn: dict(kind="two", **{k: float(LAT.loc[cn, k]) for k in ("a1", "l1", "a2", "l2")})
OBS_EU = m66.CONFIGS["欧洲（两尺度）"]


def chol(C):
    w, V = np.linalg.eigh(C)
    return V * np.sqrt(np.clip(w, 1e-12, None))


def setup():
    xy = m66.build_grid(SIDE, m66.CELL)
    M = len(xy)
    gx = xy[:, 0] / xy[:, 0].max()
    psiH = float(m66.Psi(m66.T_H))
    return dict(xy=xy, M=M, gx=gx, psiH=psiH, b=np.full(M, psiH), cap=np.ones(M), B_E=0.25 * M * psiH,
                cost=1.8 - 1.2 * gx, p=0.10 + 0.40 * gx)


def losses(S, C, G):
    Z = (chol(C) @ G).T
    return (Z > norm.ppf(1 - S["p"])[None]).astype(float) * S["psiH"]


def stats(S, u, loss, C):
    full = float(u @ S["b"])
    dl = full - loss @ u
    Lagg = loss @ u
    w = u * S["p"]
    return dict(full=full, mean=dl.mean(), min=dl.min(), max=dl.max(),
                **{f"r{b}": dl.mean() / np.quantile(dl, 1 - b) for b in BETAS},
                phi10=np.quantile(Lagg, 0.90) / Lagg.mean(), phi05=np.quantile(Lagg, 0.95) / Lagg.mean(),
                meff=w.sum() ** 2 / (w @ C @ w), rho_mean=float(C[~np.eye(len(C), dtype=bool)].mean()))


def optimise(S, cfg, G):
    C = m66.corr_of(S["xy"], cfg)
    loss = losses(S, C, G)
    mc = m66.min_cvar_lp(loss, S["b"], S["cap"], S["B_E"], m66.BETA)
    r = m66.solve_osqp(loss, S["b"], S["cost"], S["cap"], S["B_E"], m66.BETA, 1.20 * mc["cvar"])
    return r, C, loss


def main():
    rng = np.random.default_rng(SEED)
    S = setup()
    G = rng.standard_normal((S["M"], m66.K))
    L = ["=" * 78, "69 — rem:beta-floor 与 PPT 押金倍数：潜在尺度两尺度相关下的数字（24×24，16 km）", "=" * 78, ""]
    L.append(f"{'相关':10s} {'状态':>7s} {'平均ρ':>6s} {'M_eff':>6s} {'无逆转':>7s} {'均值':>7s} {'最小':>7s} {'最大':>7s}"
             + "".join(f" {'β=' + format(b, '.2f'):>7s}" for b in BETAS) + f" {'Φ*/E[L] .10':>11s} {'.05':>5s}")
    sol, rows = {}, []
    cfgs = {"旧设定": m66.CONFIGS["旧设定（ρc 0.149 + Matérn 26 km）"], "欧洲": latent("欧洲"),
            "北美": latent("北美"), "大洋洲": latent("大洋洲")}
    for nm, cfg in cfgs.items():
        r, C, loss = optimise(S, cfg, G)
        sol[nm] = r["u"]
        s = stats(S, r["u"], loss, C)
        rows.append(dict(case=nm, status=r["status"], **s))
        L.append(f"{nm:10s} {r['status']:>7s} {s['rho_mean']:6.3f} {s['meff']:6.1f} {s['full']:7.0f} {s['mean']:7.0f} {s['min']:7.0f} {s['max']:7.0f}"
                 + "".join(f" {s[f'r{b}']:7.2f}" for b in BETAS) + f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
        print(L[-1], flush=True)
    L += ["  比值 = 交付降温均值 / 其 (1−β) 分位数 = α^risk(β)/α；旧设定一行用于核对 rem 的原数字",
          "  （0.97 / 1.17 / 1.44 / 1.68 / 2.61，均值 2590、无逆转 3664、最小 219）", ""]

    L.append("敏感性：部署固定为欧洲潜在相关下的最优解，同一组抽样，只换相关（β = 0.95 的比值，及相对独立的倍数）")
    u = sol["欧洲"]
    I = np.eye(S["M"])
    cases = {"独立": I, "观测尺度（66 欧洲）": m66.corr_of(S["xy"], OBS_EU),
             "潜在尺度（67 欧洲）": m66.corr_of(S["xy"], cfgs["欧洲"]),
             "潜在尺度（67 大洋洲）": m66.corr_of(S["xy"], cfgs["大洋洲"])}
    base = None
    for nm, C in cases.items():
        s = stats(S, u, losses(S, C, G), C)
        base = base or s["r0.95"]
        L.append(f"  {nm:18s} 平均ρ {s['rho_mean']:.3f}  M_eff {s['meff']:6.1f}  β=.95 比值 {s['r0.95']:.3f}"
                 f"  ×{s['r0.95'] / base:.2f}  Φ*/E[L] {s['phi10']:.2f}")
        print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv("out/latent_remark_numbers.csv", index=False, encoding="utf-8-sig")
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
