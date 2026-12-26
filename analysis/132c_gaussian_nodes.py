"""132c - Pilot metrics of the Gaussian-copula persistence nodes of script 131c.

Runs the metrics of script 132 (no portfolio optima) for the new engine results and writes them to a separate file,
because script 132 rewrites out/wu/pilot_metrics.npz from the tags it is given. Script 132 is unchanged.
Output: out/wu/pilot_metrics_g_nodes.npz (keys as pilot_metrics.npz), out/summary_132c.txt
"""
import sys
import importlib.util as ilu


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


TAGS = [f"g_phi{p:g}_ann" for p in (0.3, 0.5, 0.7, 0.8, 0.95)]


def main(tags):
    m132 = _load("m132", "132_pilot_metrics.py")
    m132.OUT = "out/wu/pilot_metrics_g_nodes.npz"
    m132.SUMMARY = "out/summary_132c.txt"
    m132.NO_OPT = set(m132.NO_OPT) | set(tags) | {"indep"}      # metrics only
    m132.main(["indep"] + list(tags))                   # independent cells first: the reference of the SD ratio


if __name__ == "__main__":
    main(sys.argv[1:] or TAGS)
