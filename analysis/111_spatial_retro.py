"""111 - retrospective buffer test with the full spatial model (Sec. 4.6; previously only a rolling quantile of regional annual loss).

Object: uniform afforestation on the 1,803 pilot cells; annual loss = the average of each cell's natural-disturbance loss fraction (GFC x drivers).
Test years Y = 2011-2022, using only data before Y:
  framework (spatial): Cox (fitted on 2001..Y-1, covariates clim) + LANDFIRE floor give each cell's annual hazard r_m; a cell reverses in a year with probability r_m; between cells the North America latent-scale two-scale annual correlation (script 67); buffer = 95% quantile of the portfolio annual-loss forecast (K = 20000).
  framework (no floor): Cox only.
  lognormal: rolling lognormal 95% quantile of the 2001..Y-1 annual loss series (as 80).
  fixed share: historical mean x 1.18 (protocol proxy, as 34/80).
Metrics: covered years, quantile score QS (lower is better), buffer / loss.
Output: out/summary_111.txt"""
import importlib.util as ilu
import numpy as np
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_111.txt"
BETA, K = 0.95, 20000
ANNUAL = dict(a1=0.740, l1=11.6, a2=0.260, l2=385.0)


def main():
    import os
    os.environ["PILOT_HAZARD"] = "shrunk"
    m105 = _load("m105", "105_cox_pilot.py")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m88 = m90.m88
    c = m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    yrs = z["years"]
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    X = np.nan_to_num(z["fire"][:, i, j]) + np.nan_to_num(z["other"][:, i, j])
    loss = X.mean(1) * 100                                        # portfolio annual loss, % canopy
    lf = np.load("out/wu/landfire_hazard.npy")
    lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
    D = m88.gc_dist(c["lat"], c["lon"])
    C = ANNUAL["a1"] * np.exp(-D / ANNUAL["l1"]) + ANNUAL["a2"] * np.exp(-D / ANNUAL["l2"])
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    Lc = V * np.sqrt(np.clip(w, 1e-10, None))
    rng = np.random.default_rng(111)
    fn, _ = m88.multipliers(c, "fire", "ssp370")
    test = [y for y in yrs if 2011 <= y <= 2022]
    pred = {"框架：Cox + 历史下限": [], "框架：只用 Cox": [], "对数正态（区域序列）": [], "固定比例（协议代理）": []}
    for Y in test:
        last = Y - 1
        rf = m105.rate("fire", last, "clim")
        ro = m105.rate("other", last, "clim")
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        Zs = (Lc @ rng.standard_normal((c["M"], K))).T
        U = norm.cdf(Zs)
        for nm, r in (("框架：Cox + 历史下限", np.maximum(rf, lf) * mf + ro), ("框架：只用 Cox", rf * mf + ro)):
            agg = (U < np.clip(r, 0, 1)[None]).mean(1) * 100
            pred[nm].append(np.quantile(agg, BETA))
        h = loss[yrs < Y]
        lh = np.log(h)
        pred["对数正态（区域序列）"].append(np.exp(lh.mean() + lh.std(ddof=1) * norm.ppf(BETA)))
        pred["固定比例（协议代理）"].append(h.mean() * 1.18)
        print(Y, {k: round(v[-1], 2) for k, v in pred.items()}, round(float(loss[yrs == Y][0]), 2), flush=True)
    yt = np.array([loss[yrs == y][0] for y in test])
    L = ["=" * 78, f"111 — 完整空间模型的回溯押金检验（太平洋三州 {c['M']} 格点，均匀造林，检验 {test[0]}–{test[-1]}，β = {BETA}）", "=" * 78,
         f"组合年损失（% 林冠）：训练期起点 2001–2010 均值 {loss[yrs <= 2010].mean():.2f}，检验期均值 {yt.mean():.2f}，最大 {yt.max():.2f}（{test[int(np.argmax(yt))]}）", "",
         f"  {'方法':24s} {'覆盖':>7s} {'QS':>8s} {'QS 技巧':>8s} {'押金/损失':>9s}"]
    qs = lambda q: np.mean(((yt < q).astype(float) - BETA) * (q - yt))
    base = qs(np.array(pred["对数正态（区域序列）"]))
    for nm, q in pred.items():
        q = np.array(q)
        L.append(f"  {nm:24s} {int((yt <= q).sum()):3d}/{len(yt):<3d} {qs(q):8.3f} {1 - qs(q) / base:+8.2f} {q.mean() / yt.mean():9.2f}")
    L += ["", f"  {'年':>5s} {'损失':>6s} " + " ".join(f"{k[:10]:>12s}" for k in pred)]
    for k, Y in enumerate(test):
        L.append(f"  {Y:5d} {yt[k]:6.2f} " + " ".join(f"{pred[n][k]:12.2f}" for n in pred))
    L += ["", "读法",
          "  · 框架的押金来自逐格点危险率与潜在相关的组合分布，只用检验年以前的记录（Cox 逐年重拟合）；对数正态与固定比例只看区域年损失序列",
          "  · 框架的项目语义是格点整体逆转（概率 r），实际损失是格点内的部分损失；期望一致，但框架的年分布更宽，覆盖率高、押金/损失大",
          "  · QS 技巧 > 0 表示优于区域序列的对数正态"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
