"""2026-11-16: the pilot hazard changed to "Cox + LANDFIRE historical stand-replacing-fire floor" (fire); other disturbance stays Cox.
New keys written to out/wu/cox_hazard.npz: Cox_floor_fire (floor = LF), Cox_halffloor_fire (floor = 0.5 LF), LF_fire; 90's cells_split reads these by PILOT_HAZARD (cox_floor default / cox_halffloor / cox / shrunk); 102's ex-ante hazard and 104's bootstrap hazard use out/wu/landfire_hazard.npy with the same floor."""
import numpy as np

z = dict(np.load("out/wu/cox_hazard.npz"))
lf = np.load("out/wu/landfire_hazard.npy")
lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
z["LF_fire"] = lf
z["Cox_floor_fire"] = np.maximum(z["Cox_clim_fire"], lf)
z["Cox_halffloor_fire"] = np.maximum(z["Cox_clim_fire"], 0.5 * lf)
np.savez("out/wu/cox_hazard.npz", **z)
print("ok", float(np.median(z["Cox_floor_fire"])))
