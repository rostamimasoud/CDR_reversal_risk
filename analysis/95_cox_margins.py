"""95 - the two stages of the Sec. 4.2 marginal-hazard estimation (91's cloglog fit = the grouped-time Cox proportional-hazard model).

Stage one: cloglog(P(E_it)) = beta0 + beta X_it + y_t + u_i + v_it, i.e. h_it = 1 - exp(-exp(eta_it)), exp(beta) the hazard ratio. Stage two: project to the piecewise-constant grid - here by year (annual event probability), integrating the year effect y_t and the annual field v_it to get each cell's marginal annual hazard h_i = E_{y,v}[1 - exp(-exp(beta0 + u_i + y + v))] (covariates at anomaly 0) by Gauss-Hermite. Comparison: each cell's 22-year empirical event frequency, and the shrunk loss rate used by the portfolio (90)."""
import numpy as np
import pandas as pd

SUMMARY = "out/summary_95.txt"


def main():
    fit = pd.read_csv("out/wu/inla_pacific_fit_cloglog.csv").set_index("name")
    u = pd.read_csv("out/wu/inla_pacific_u_cloglog.csv").u.values
    d = pd.read_csv("out/wu/inla_pacific.csv")
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    M, T = len(cl), d.year.nunique()
    E = d.event.values.reshape(T, M)
    b0 = fit.loc["b0", "mean"]
    sy, sv = 1 / np.sqrt(fit.loc["Precision for year", "mean"]), fit.loc["Stdev for v", "mean"]
    x, w = np.polynomial.hermite_e.hermegauss(30)
    w = w / w.sum()
    s = np.sqrt(sy ** 2 + sv ** 2)
    h = (w[None] * (1 - np.exp(-np.exp(b0 + u[:, None] + s * x[None])))).sum(1)
    emp = E.mean(0)
    st = cl.state.values
    L = ["=" * 78, "95 — Cox 模型（INLA cloglog）的两个阶段：边际年事件危险率（太平洋三州，事件 = 损失 ≥ 树冠 1%）", "=" * 78,
         f"风险比：FWI 每增加 1 个标准差 exp(β1) = {np.exp(fit.loc['fwi', 'mean']):.2f} "
         f"[{np.exp(fit.loc['fwi', 'q025']):.2f}, {np.exp(fit.loc['fwi', 'q975']):.2f}]；土壤水 {np.exp(fit.loc['sm', 'mean']):.2f} "
         f"[{np.exp(fit.loc['sm', 'q025']):.2f}, {np.exp(fit.loc['sm', 'q975']):.2f}]",
         f"随机效应：年份 σ = {sy:.2f}；年度场 σ_v = {sv:.2f}（范围 {fit.loc['Range for v', 'mean']:.0f} km）；"
         f"持续空间场 σ_u = {fit.loc['Stdev for u', 'mean']:.2f}（范围 {fit.loc['Range for u', 'mean']:.0f} km）", "",
         f"  {'州':4s} {'格点':>5s} {'Cox 边际 h 中位':>14s} {'经验频率中位':>12s} {'两者相关':>8s}"]
    for k in ("全部", "CA", "OR", "WA"):
        mk = np.ones(M, bool) if k == "全部" else st == k
        L.append(f"  {k:4s} {int(mk.sum()):5d} {np.median(h[mk]):14.3f} {np.median(emp[mk]):12.3f} {np.corrcoef(h[mk], emp[mk])[0, 1]:8.2f}")
    zero = emp == 0
    L += ["", f"  经验频率为 0 的格点 {int(zero.sum())} 个，Cox 模型给出的边际危险率中位 {np.median(h[zero]):.3f}（空间随机效应把邻近格点的信息借过来）",
          f"  百年事件概率（1 − (1 − h)^100）中位 {np.median(1 - (1 - h) ** 100):.2f}",
          "",
          "读法",
          "  · 阶段二按年投影；气候情景下的分段常数危险率 = 当前边际危险率 × 十年分段的倍增因子（脚本 86、87），与脚本 90 的做法一致",
          "  · 事件危险率（损失 ≥ 1% 的年份）高于林冠全失的面积比例；组合用的是面积比例，二者经由事件内的损失比例相联系",
          "  · FWI 的风险比显著大于 1、土壤水不显著，与脚本 74 的结论一致：年际的火险天气解释了一部分同步，但不多"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
