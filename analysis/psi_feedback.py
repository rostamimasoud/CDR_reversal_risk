"""The carbon-climate-feedback version of Psi(T) and Delta(t, T), the same definition as the base paper's default climate model (cipo AR6(feedback=True)).

Script 28's Psi equals cipo AR6(feedback=False) (98's tier-three check: difference < 5e-6). Here 28's unit (RE = 1) is kept and multiplied by cipo's feedback correction factor Psi_fb(T)/Psi_nofb(T) (closed form, interpolated on a 0.05-year grid): Psi*(T) = Psi_28(T) [Psi_cipo,fb(T) / Psi_cipo,nofb(T)].
Usage: import psi_feedback; psi_feedback.patch(m66) - replace the module's Psi and delta_cool (Delta = Psi((T_H - t)_+))."""
import sys
import numpy as np

sys.path.insert(0, "../base_repo")
_GRID = np.arange(0.0, 400.0 + 1e-9, 0.05)
_RATIO = None


_CACHE = "out/wu/psi_feedback_ratio.npy"


def _ratio():
    global _RATIO
    if _RATIO is None:
        import os
        if os.path.exists(_CACHE):
            _RATIO = np.load(_CACHE)
        else:
            from cipo_min.climate import AR6
            from cipo_min.profiles import PermanentRemoval
            pr = PermanentRemoval()
            a = np.array([float(pr.cooling(AR6(feedback=True), float(t))) for t in _GRID[1:]])
            b = np.array([float(pr.cooling(AR6(feedback=False), float(t))) for t in _GRID[1:]])
            _RATIO = np.r_[a[0] / b[0], a / b]
            np.save(_CACHE, _RATIO)
    return _RATIO


def patch(mod):
    base = mod.Psi
    r = _ratio()

    def Psi(T):
        T = np.asarray(T, float)
        return base(T) * np.interp(T, _GRID, r)

    def delta_cool(t, T_H):
        return Psi(np.maximum(np.asarray(T_H, float) - np.asarray(t, float), 0.0))

    mod.Psi, mod.delta_cool = Psi, delta_cool
    mod.PSI_FEEDBACK = True
    return mod
