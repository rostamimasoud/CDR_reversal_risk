"""113 - global GFC forest loss split by driver into wildfire (Sims class 5) and other natural disturbance (class 7), yearly, 1/12 deg (input of the multi-region portfolio B). Reuses the tile aggregation of script 62 (script 89 only did the four Pacific tiles); cache directory as 89, resumable; the multiprocessing functions are in gfc_fire_other_worker.py.
Output: out/wu/gfc_fire_other_global.nc (loss_fire, loss_other, fractions of cell area, same grid as gee_global_8km.nc)"""
import glob
import os
import time
import numpy as np
import gfc_fire_other_worker as W


def aggregate():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    m58 = W.m62.m58
    m58.drivers()
    files = sorted(glob.glob(os.path.join(m58.GFC_DIR, "*.tif")))
    t = time.time()
    with ProcessPoolExecutor(m58.WORKERS) as ex:
        futs = [ex.submit(W.run, f) for f in files]
        for k, fu in enumerate(as_completed(futs), 1):
            name, st = fu.result()
            if k % 20 == 0 or k == len(files):
                print(f"  {k}/{len(files)}  {time.time() - t:.0f} s  {name} {st}", flush=True)


def merge_check():
    import xarray as xr
    try:
        W.m62.merge()
    except AttributeError:
        pass                                     # 62.merge's check line references loss_natural, which is absent here
    d = xr.open_dataset(W.m62.OUT)
    g = xr.open_dataset(W.m62.m58.m54.OUT)
    tot = d.loss_fire.values + d.loss_other.values
    print("火 + 其他 与 loss_nat_gfw 的最大差", float(np.nanmax(np.abs(tot - g.loss_nat_gfw.values))), flush=True)


if __name__ == "__main__":
    aggregate()
    merge_check()
