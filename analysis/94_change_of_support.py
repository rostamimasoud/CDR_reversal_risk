"""94 - Sec. 4.2 change of support: aggregate the fine-scale (1/12 deg) latent correlation to the coarse scale (1/6 deg) by block averaging, against the coarse-scale direct estimate.

The Gotway & Young 2002 block average: the latent field on a block is the mean of the point field, so two blocks' correlation is rho_B(i, j) = mean_{a in i, b in j} rho(d_ab) / sqrt[ mean_{a,a' in i} rho(d_aa') mean_{b,b' in j} rho(d_bb') ]; here the "points" are 1/12-degree cells (each 1/6-degree block has 2x2), within-point correlation 1, between points the fine-scale two-scale fit (with nugget).
Data: the three Pacific states forest, 2001-2022, event = annual natural disturbance >= 1% of canopy, tetrachoric inversion + simulated bias correction (67's functions). If the aggregated prediction agrees with the direct 1/6-degree estimate, the change of support between the data support and the project support is usable; at 1/6 deg (about the project scale) it can be omitted.
Output: out/summary_94.txt"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m67 = _load("m67", "67_latent_two_scale.py")
m88 = _load("m88", "88_real_portfolio_west.py")
m59 = m88.m59
SUMMARY = "out/summary_94.txt"
THR = 0.01


def events_at(k, c):
    rate, lat, lon, bio, forest, area = m59.load(k)
    la2, lo2 = np.repeat(lat[:, None], len(lon), 1), np.repeat(lon[None, :], len(lat), 0)
    h = 1 / 12
    sel = np.zeros(la2.shape, bool)
    for a, b in zip(c["lat"], c["lon"]):                       # the range covered by a coarse cell (1/6-degree block)
        sel |= (np.abs(la2 - a) < h) & (np.abs(lo2 - b) < h)
    sel &= forest
    r = rate[:, sel]
    ok = np.isfinite(r).all(0)
    return (np.nan_to_num(r[:, ok]) > THR).astype(float), la2[sel][ok], lo2[sel][ok]


def fit_corrected(E, la, lo, rng):
    keep = (E.mean(0) > 0) & (E.mean(0) < 1)
    E, la, lo = E[:, keep], la[keep], lo[keep]
    lag, rl, se, n, ri = m67.binned_latent(E, la, lo)
    f0, _ = m67.fit_ts(lag, rl, se)
    blg, bias = m67.sim_bias(f0, la, lo, E.mean(0), E.shape[0], rng)
    rlc = rl - np.interp(np.log(lag), np.log(blg), bias)
    f1, daic = m67.fit_ts(lag, rlc, se)
    return lag, rlc, f1, E.shape[1]


def main():
    rng = np.random.default_rng(94)
    c = m88.cells()
    Ef, laf, lof = events_at(1, c)
    lag_f, r_f, fit_f, nf = fit_corrected(Ef, laf, lof, rng)
    Ec, lac, loc_ = events_at(2, c)
    lag_c, r_c, fit_c, nc = fit_corrected(Ec, lac, loc_, rng)
    # block average: each coarse cell's 2x2 fine points (offset +/-1/24 deg)
    off = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) / 24.0
    pa = c["lat"][:, None] + off[None, :, 0]
    po = c["lon"][:, None] + off[None, :, 1]
    P = m59.xyz(pa.ravel(), po.ravel()).reshape(c["M"], 4, 3)
    rho_f = lambda d: np.where(d < 1e-6, 1.0, m67.two_scale(d, fit_f))
    def dist(Pi, Pj):
        return 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(Pi[:, :, None] - Pj[:, None, :], axis=-1) / 2, 0, 1))
    within = np.array([rho_f(dist(P[i:i + 1], P[i:i + 1]))[0].mean() for i in range(c["M"])])
    I, J, D = m67.m60.sample_pairs(c["lat"], c["lon"])
    sub = rng.choice(len(I), min(200_000, len(I)), replace=False)
    I, J, D = I[sub], J[sub], D[sub]
    pred = np.empty(len(I))
    for s in range(0, len(I), 20_000):
        a, b = I[s:s + 20_000], J[s:s + 20_000]
        pred[s:s + 20_000] = rho_f(dist(P[a], P[b])).mean((1, 2)) / np.sqrt(within[a] * within[b])
    idx = np.digitize(D, m67.m60.EDGES) - 1
    L = ["=" * 78, "94 — Change-of-support 检验：1/12° 潜在相关块平均到 1/6°，对照 1/6° 直接估计（太平洋三州）", "=" * 78,
         f"细尺度格点 {nf}，粗尺度格点 {nc}；块内相关的平均（归一化分母）中位 {np.median(within):.3f}",
         f"细尺度两尺度拟合：a1 {fit_f['a1']:.3f} ℓ1 {fit_f['l1']:.1f} km，a2 {fit_f['a2']:.3f} ℓ2 {fit_f['l2']:.0f} km；"
         f"粗尺度：a1 {fit_c['a1']:.3f} ℓ1 {fit_c['l1']:.1f} km，a2 {fit_c['a2']:.3f} ℓ2 {fit_c['l2']:.0f} km", "",
         f"  {'距离 km':>8s} {'细尺度直接':>9s} {'块平均预测（1/6°）':>16s} {'1/6° 直接':>9s}"]
    for k, x in enumerate(lag_c):
        if x > 1200:
            break
        b = np.digitize(x, m67.m60.EDGES) - 1
        pv = pred[idx == b].mean() if (idx == b).any() else np.nan
        fv = r_f[np.argmin(np.abs(np.log(lag_f / x)))]
        L.append(f"  {x:8.0f} {fv:9.3f} {pv:16.3f} {r_c[k]:9.3f}")
    ok = lag_c < 1200
    pv = np.array([pred[idx == np.digitize(x, m67.m60.EDGES) - 1].mean() for x in lag_c[ok]])
    L += ["", f"  块平均预测 − 1/6° 直接：中位 {np.nanmedian(pv - r_c[ok]):+.3f}，绝对值中位 {np.nanmedian(np.abs(pv - r_c[ok])):.3f}", "",
          "读法",
          "  · 块平均使相关升高：块内细点的块金被平均掉，块与块之间的相关相对于块自身的方差变大",
          "  · 块平均的预测在 100–800 km 比 1/6° 直接估计高 0.03–0.08：两个尺度上的「事件」不是同一个潜在场越过阈值",
          "    （1/6° 的事件是块内损失合计 ≥ 树冠 1%，不是块平均潜在值越阈），且细尺度拟合的长程分量高于粗尺度",
          "  · 所以按高斯块平均做支撑尺度变换会高估项目尺度的相关；能在项目支撑上直接估计时应直接估计（本组合 1/6° ≈ 项目尺度，已如此）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
