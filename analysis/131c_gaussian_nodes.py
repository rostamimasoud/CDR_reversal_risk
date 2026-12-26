"""131c - Year-by-year engine for the Gaussian copula at the persistence nodes of the t copula.

Script 131 runs the persistent engine for the t copula at phi = 0.3, 0.5, 0.7, 0.8, 0.9, 0.95 and for the Gaussian
copula at phi = 0.9 only. This script adds the Gaussian copula at phi = 0.3, 0.5, 0.7, 0.8 and 0.95 with the same
engine, thresholds (Gaussian tables of script 130b) and seed, so that both copulas are shown at the same nodes in
Gaussian persistence nodes. Script 131 is unchanged.
Output: out/wu/engine_g_phi<phi>_ann.npz for the new nodes
"""
import sys
import importlib.util as ilu


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PHIS = (0.3, 0.5, 0.7, 0.8, 0.95)
TAGS = [f"g_phi{p:g}_ann" for p in PHIS]


def main(tags):
    m131 = _load("m131", "131_annual_engine.py")
    for p in PHIS:
        m131.CONFIGS[f"g_phi{p:g}_ann"] = ("persist", "g", p, True)
    m131.main(tags)


if __name__ == "__main__":
    main(sys.argv[1:] or TAGS)
