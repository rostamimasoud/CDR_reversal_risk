"""79b - supplement to 79: match the t copula at the portfolio's own reversal-probability level.

79's "match" makes t and Gaussian agree at the annual event frequencies p = 0.045, 0.091; the portfolio's century reversal probability is 0.10-0.50, and at that level the multivariate-t common scale factor does almost nothing (the threshold at p = 0.5 is 0, and dividing by the scale factor does not change the sign), so 79's difference mostly comes from how the annual-extreme-event correlation transfers to the century scale, not from tail dependence itself.

This matches at p = 0.318 (the middle of the portfolio reversal probabilities, and a value already in 79's table): t and Gaussian agree on the simultaneous frequency of typical reversal events, and only tail dependence differs. Same settings and random numbers."""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m79 = _load("m79", "79_t_copula.py")
m66, m69 = m79.m66, m79.m69
P_MATCH = 0.318
NU = {"欧洲": 4.0, "大洋洲": 2.5}
SUMMARY = "out/summary_79b.txt"


def main():
    rng = np.random.default_rng(79)
    m79.NUS = tuple(sorted(set(NU.values()))) + (np.inf,)
    tables = m79.apparent_tables([P_MATCH], rng)
    S = m69.setup()
    G = rng.standard_normal((S["M"], m66.K))                    # the Gaussian and t cases use the same random numbers
    L = ["=" * 78, f"79b — t copula 在组合的逆转概率水平（p = {P_MATCH}）上匹配", "=" * 78, "",
         f"  {'情形':30s} {'状态':>7s} {'参数ρ':>6s}" + "".join(f" {'β=' + format(b, '.2f'):>7s}" for b in m69.BETAS)
         + f" {'Φ*/E[L] .10':>11s} {'.05':>5s}"]
    for reg, nu in NU.items():
        CG = m66.corr_of(S["xy"], m69.latent(reg))
        W = rng.chisquare(nu, m66.K)
        for nm, n_, C, w in (("高斯", np.inf, CG, None),
                             (f"t(ν={nu:g})，在 p = {P_MATCH} 匹配", nu, m79.matched(CG, tables[nu][P_MATCH]), W)):
            loss = m79.losses_t(S, C, G, w, n_)
            r = m79.solve(S, loss)
            s = m69.stats(S, r["u"], loss, C)
            L.append(f"  {reg + ' ' + nm:30s} {r['status']:>7s} {s['rho_mean']:6.3f}" + "".join(f" {s[f'r{b}']:7.2f}" for b in m69.BETAS)
                     + f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
            print(L[-1], flush=True)
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
