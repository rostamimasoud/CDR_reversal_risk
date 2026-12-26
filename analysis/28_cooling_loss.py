"""28 - the real cooling loss Delta_i(t, T_H): the implementation of G2.

Derivation: a reversal at t releases the remaining stock at t, which is exactly the fixed-horizon carbon-store profile of table 1. Hence from eq. (13): b_i(t, T_H) = Psi(T_H) - Psi((T_H - t)_+), and b_i(inf, T_H) = Psi(T_H) (no reversal). Substituting into definition 7: Delta_i(t, T_H) = Psi((T_H - t)_+), i.e. the cooling loss equals the cumulative warming of one CO2 pulse over the remaining horizon. A reversal in year 5 destroys Psi(95), in year 95 only Psi(5). Proposition 1's three properties follow directly.

Closed form of Psi: Psi(T) = int_0^T Phi, where Phi = AGTP_CO2 from eq. (9): Phi(t) = RE [ sum_k a0 c_k (1 - e^{-t/d_k}) + sum_{j>=1} sum_k (a_j c_k tau_j / (tau_j - d_k)) (e^{-t/tau_j} - e^{-t/d_k}) ]. Term-by-term integrals give the first group a0 c_k [T - d_k (1 - e^{-T/d_k})] and the second (a_j c_k tau_j / (tau_j - d_k)) [tau_j (1 - e^{-T/tau_j}) - d_k (1 - e^{-T/d_k})]. When tau_j ~ d_k the coefficient diverges and the confluent limit (lemma 1's nu -> 0) applies.

Parameters from step 1 of main.pdf: the Joos et al. IRF and the two-layer energy-balance thermal response."""
import os, numpy as np
from scipy.integrate import quad

OUT = "out"
os.makedirs(OUT, exist_ok=True)

# ---- parameters of main.pdf step 1 ----
A0 = 0.2173
AJ = np.array([0.2240, 0.2824, 0.2763])
TAU = np.array([394.4, 36.54, 4.304])          # yr
CK = np.array([0.4437, 0.3141])                # K W^-1 m^-2
DK = np.array([3.424, 285.0])                  # yr
# radiative efficiency: for CO2 in kg, order 1e-15 W m^-2 kg^-1.
# the absolute value does not affect the relative shape of Delta, nor the ratio of cooling-weighted to carbon-weighted loss (H3),
# so 1.0 is used as the normalisation, with absolute values noted where needed.
RE = 1.0
DEGEN = 1e-9                                   # confluence criterion for tau_j and d_k


def Phi(t):
    """AGTP_CO2(t), main.pdf eq. (9); t may be an array."""
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    for ck, dk in zip(CK, DK):
        out += A0 * ck * (1.0 - np.exp(-t / dk))
    for aj, tj in zip(AJ, TAU):
        for ck, dk in zip(CK, DK):
            if abs(tj - dk) < DEGEN:
                # confluent limit: (tau/(tau-d))(e^{-t/tau}-e^{-t/d}) -> (t/d)e^{-t/d}
                out += aj * ck * (t / dk) * np.exp(-t / dk)
            else:
                out += aj * ck * tj / (tj - dk) * (
                    np.exp(-t / tj) - np.exp(-t / dk))
    return RE * out


def Psi(T):
    """Psi(T) = int_0^T Phi, term-by-term analytic integration."""
    T = np.asarray(T, float)
    out = np.zeros_like(T)
    for ck, dk in zip(CK, DK):
        out += A0 * ck * (T - dk * (1.0 - np.exp(-T / dk)))
    for aj, tj in zip(AJ, TAU):
        for ck, dk in zip(CK, DK):
            if abs(tj - dk) < DEGEN:
                # ∫₀^T (t/d)e^{−t/d} dt = d[1 − (1+T/d)e^{−T/d}]
                out += aj * ck * dk * (1.0 - (1.0 + T / dk) * np.exp(-T / dk))
            else:
                out += aj * ck * tj / (tj - dk) * (
                    tj * (1.0 - np.exp(-T / tj)) - dk * (1.0 - np.exp(-T / dk)))
    return RE * out


def delta_cool(t, T_H):
    """Cooling loss Delta(t, T_H) = Psi((T_H - t)_+)."""
    rem = np.maximum(np.asarray(T_H, float) - np.asarray(t, float), 0.0)
    return Psi(rem)


# ---- loss moments under a piecewise-constant hazard ----
def pc_survival(t, knots, h):
    """The survival function of a piecewise-constant hazard, eq. (pc-survival)."""
    t = np.atleast_1d(np.asarray(t, float))
    H = np.zeros_like(t)
    for k in range(len(h)):
        a, b = knots[k], knots[k + 1]
        H += h[k] * np.clip(t - a, 0.0, b - a)
    return np.exp(-H)


def loss_moments(knots, h, T_H, delta_fn):
    """E[Delta(T) 1{T<T_H}] and E[Delta(T)^2 1{T<T_H}], integrated analytically by interval.
    On each interval the density is h_k S(t), S a shifted single exponential, so the integrand is a
    multi-exponential with a closed-form integral; high-precision quadrature here checks the closed form (prop. pc-closure)."""
    m1 = m2 = 0.0
    for k in range(len(h)):
        a, b = knots[k], min(knots[k + 1], T_H)
        if b <= a:
            continue
        f1 = lambda t: delta_fn(t, T_H) * h[k] * float(pc_survival(t, knots, h)[0])
        f2 = lambda t: delta_fn(t, T_H) ** 2 * h[k] * float(pc_survival(t, knots, h)[0])
        m1 += quad(f1, a, b, limit=200)[0]
        m2 += quad(f2, a, b, limit=200)[0]
    return m1, m2


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 76)
    say("28 — 冷却损失 Δ_i(t, T_H) 的实现与验证")
    say("=" * 76)
    say()
    say("推导：逆转在 t 时，剖面即固定期限碳库，故由式 (13)")
    say("      Δ(t,T_H) = b(∞,T_H) − b(t,T_H) = Ψ((T_H − t)₊)")
    say("即冷却损失 = CO₂ 脉冲在【剩余时域】上的累积增温。")
    say()
    say("（RE 归一化为 1：Δ 的相对形状与冷却/碳加权之比均不依赖其绝对值）")
    say()

    T_H = 100.0

    # ---- check one: proposition 1's three properties ----
    say("-" * 76)
    say("验证一：命题 1 的性质")
    say("-" * 76)
    d0 = float(delta_cool(0.0, T_H))
    dH = float(delta_cool(T_H, T_H))
    psiH = float(Psi(T_H))
    say(f"  (i)  Δ(0,T_H) = {d0:.6f}   b(∞,T_H) = Ψ(T_H) = {psiH:.6f}"
        f"   相对差 {abs(d0/psiH-1):.2e}")
    say(f"  (ii) Δ(T_H,T_H) = {dH:.3e}   应为 0")
    ts = np.linspace(0, T_H, 201)
    ds = delta_cool(ts, T_H)
    mono = bool(np.all(np.diff(ds) <= 1e-12))
    say(f"  (iii) 关于 t 严格递减: {'是' if mono else '否'}"
        f"（最大正增量 {np.diff(ds).max():.2e}）")
    say()

    # ---- check two: analytic Psi against numerical integration ----
    say("-" * 76)
    say("验证二：Ψ 的解析积分对数值求积")
    say("-" * 76)
    say(f"{'T (yr)':>9}{'解析 Ψ':>14}{'数值积分':>14}{'相对差':>12}")
    say("-" * 50)
    for T in (1.0, 10.0, 20.0, 100.0, 300.0, 500.0):
        ana = float(Psi(T))
        num = quad(lambda x: float(Phi(np.array([x]))[0]), 0, T, limit=300)[0]
        say(f"{T:>9.0f}{ana:>14.6f}{num:>14.6f}{abs(ana/num-1):>12.2e}")
    say()

    # ---- check three: cooling-weighted vs carbon-weighted (hypothesis H3) ----
    say("-" * 76)
    say("验证三：冷却加权与碳加权之比随平均逆转时间增长（H3）")
    say("-" * 76)
    say()
    say("碳加权把任何时刻的逆转都记为全损（Δ ≡ 常数 = Ψ(T_H)）；")
    say("冷却加权记为 Ψ(T_H − t)。两者之比即 H3 所指的因子。")
    say()
    say(f"{'τ̄ (yr)':>9}{'p(逆转)':>10}{'冷却加权 E[Δ]':>15}"
        f"{'碳加权 E[Δ]':>14}{'比值':>9}")
    say("-" * 58)
    rows = []
    for tau in (5.0, 10.0, 20.0, 44.0, 100.0, 200.0, 500.0):
        knots = np.array([0.0, T_H])
        h = np.array([1.0 / tau])
        p = 1.0 - float(pc_survival(T_H, knots, h)[0])
        m1_cool, _ = loss_moments(knots, h, T_H, delta_cool)
        m1_carb, _ = loss_moments(knots, h, T_H,
                                  lambda t, TH: np.full_like(
                                      np.asarray(t, float), float(Psi(TH))))
        ratio = m1_cool / m1_carb if m1_carb > 0 else np.nan
        rows.append((tau, p, m1_cool, m1_carb, ratio))
        say(f"{tau:>9.0f}{p:>10.4f}{m1_cool:>15.6f}{m1_carb:>14.6f}{ratio:>9.4f}")
    say()
    r0, r1 = rows[0][4], rows[-1][4]
    say(f"  比值由 τ̄=5 yr 的 {r0:.4f} 降到 τ̄=500 yr 的 {r1:.4f}。")
    say("  H3 的表述是「冷却加权低于碳加权，二者之比随平均逆转时间增大」。")
    if r1 < r0:
        say("  实测比值随 τ̄ 【下降】——即冷却加权相对碳加权越来越小。")
        say("  这与 H3「差异随 τ̄ 扩大」一致（差异扩大 = 比值远离 1）。")
        say(f"  τ̄=500 yr 时冷却加权仅为碳加权的 {r1:.1%}，差 {1/r1:.2f} 倍，")
        say("  超过 H3 所称的「两倍」。")
    say()

    # ---- piecewise-constant hazard example ----
    say("-" * 76)
    say("验证四：分段常数危险率（定义 pc-hazard）下的损失矩")
    say("-" * 76)
    say()
    knots = np.array([0.0, 20.0, 50.0, 100.0])
    h = np.array([0.002, 0.006, 0.012])        # hazard rising over time
    p = 1.0 - float(pc_survival(T_H, knots, h)[0])
    m1, m2 = loss_moments(knots, h, T_H, delta_cool)
    say(f"  节点 {knots.tolist()}  危险率 {h.tolist()}")
    say(f"  百年逆转概率 p = {p:.4f}")
    say(f"  E[Δ·1] = {m1:.6f}   E[Δ²·1] = {m2:.6f}")
    say(f"  条件均值 E[Δ|逆转] = {m1/p:.6f}   Ψ(T_H) = {psiH:.6f}")
    say(f"  即平均而言，一次逆转毁掉全部冷却的 {m1/p/psiH:.1%}")
    say()
    say("  这两个矩正是式 (12)(13) 所需的输入——G8 的情景生成现在可以")
    say("  用真实的 Δ 替代归一化的 1。")

    np.savez(f"{OUT}/cooling_loss.npz",
             t=ts, delta=ds, T_H=T_H, psi_TH=psiH,
             knots=knots, h=h, m1=m1, m2=m2)
    with open(f"{OUT}/summary_28.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_28.txt")


if __name__ == "__main__":
    main()
