"""65 - download the inputs required by ACR Risk Tool v2.0 and aggregate them to the protocol's area shares by project boundary.

Data vs actual source: WHP 2023 class (Sec. 3.4, Dillon 2023, RDS-2015-0047-4) - the USFS research archive returns 403 locally, so the same data service on the federal GeoPlatform is used (the service description is the 2023 version with the 2024-07-17 correction), values 1-7; NFHL flood zones (Sec. 3.6, FEMA) - the FEMA server is unreachable locally, so the Esri Living Atlas relay of FEMA NFHL is used (fields FLD_ZONE, ZONE_SUBTY the same), but the "reduced set" only has A/V and shaded X, not the minimal-risk X or unmapped areas, so the uncovered fraction is bounded between 0% and 5%; NIDRM pct_tbaloss (Sec. 3.5) - only on the USFS site (403), the accessible ArcGIS service has only rendered tiles, no values, so missing for now; WGI (Sec. 3.2) - World Bank API, six indicators averaged over the last five years (2019-2023); project boundaries - shape.json of the Badgley et al. California improved-forest-management database v1.0 (Zenodo 4630684), 68 of 116 projects have boundaries, the rest only points and are skipped.

Output: ../protocols/inputs/acr_inputs_by_project.csv, summary_65.txt"""
import os
import io
import json
import time
import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import shape

ROOT = "../protocols/inputs"
SHAPES = f"{ROOT}/project_shapes"
OUT = f"{ROOT}/acr_inputs_by_project.csv"
SUMMARY = "out/summary_65.txt"
WHP = ("https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/"
       "USFS_EDW_RMRS_WildfireHazardPotentialClassified/ImageServer/exportImage")
NFHL = ("https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
        "USA_Flood_Hazard_Reduced_Set_gdb/FeatureServer/0/query")
WGI = "https://api.worldbank.org/v2/country/USA/indicator/{}?source=3&format=json&date=2019:2023"
WHP_CLASS = {1: "very_low", 2: "low", 3: "moderate", 4: "high", 5: "very_high",
             6: "non_burnable", 7: "water"}
RES_WHP = 0.0025          # about 270 m native resolution
RES_FLOOD = 0.0005        # about 50 m; flood polygons are narrow and need finer resolution
# the X sub-types in ACR table 8's 1% column; other shaded-X sub-types (e.g. "future conditions 1%") are not in the table,
# conservatively put at 1% (they sit near the 1% annual-chance line, above the minimal-risk zone)
X_SHADED_1PCT = True


def retry(fn, n=5):
    for k in range(n):
        try:
            return fn()
        except Exception:
            if k == n - 1:
                raise
            time.sleep(10 * (k + 1))


def load_geom(pid):
    g = json.load(open(f"{SHAPES}/{pid}.json"))
    feats = g["features"] if "features" in g else [g]
    from shapely.ops import unary_union
    from shapely.validation import make_valid
    return unary_union([make_valid(shape(f["geometry"])) for f in feats])   # some boundaries self-intersect


def grid_for(geom, res):
    x0, y0, x1, y1 = geom.bounds
    w, h = int(np.ceil((x1 - x0) / res)) + 2, int(np.ceil((y1 - y0) / res)) + 2
    return x0 - res, y1 + res, w, h


def mask_of(geom, west, north, w, h, res):
    return rasterize([(geom, 1)], out_shape=(h, w), transform=from_origin(west, north, res, res),
                     fill=0, dtype="uint8", all_touched=False).astype(bool)


def whp_fractions(geom):
    west, north, w, h = grid_for(geom, RES_WHP)
    p = dict(bbox=f"{west},{north - h * RES_WHP},{west + w * RES_WHP},{north}", bboxSR=4326,
             imageSR=4326, size=f"{w},{h}", format="tiff", pixelType="U8", noData=0,
             interpolation="RSP_NearestNeighbor", f="image")
    r = retry(lambda: requests.get(WHP, params=p, timeout=180))
    r.raise_for_status()
    with rasterio.open(io.BytesIO(r.content)) as s:
        a = s.read(1)
    m = mask_of(geom, west, north, w, h, RES_WHP) & (a > 0)
    vals, cnt = np.unique(a[m], return_counts=True)
    tot = cnt.sum()
    return {WHP_CLASS[int(v)]: c / tot for v, c in zip(vals, cnt) if int(v) in WHP_CLASS}, int(tot)


def flood_class(z, sub):
    z = (z or "").strip().upper()
    sub = (sub or "").strip().upper()
    if z.startswith("A") or z.startswith("V"):
        return "A_or_V"
    if z == "D":
        return "no_data"                       # unmapped flood zone, treated as ACR no-NFHL (5%)
    if z in ("X", "B"):
        if ("0.2" in sub or "LEVEE" in sub or "DEPTH LESS THAN 1" in sub
                or (X_SHADED_1PCT and "1 PERCENT" in sub)):
            return "B_or_X_shaded"
        return "C_or_X_unshaded"
    return "C_or_X_unshaded"


TILE_DEG = 0.25           # query large projects in bounding-box blocks; a whole-box query returns 504


def _get_json(params):
    def go():
        r = requests.get(NFHL, params=params, timeout=180)
        r.raise_for_status()
        return r.json()
    return retry(go, n=6)


def nfhl_features(geom):
    """Query in 0.25-degree blocks that intersect the project; geometry simplified to about 10 m to cut traffic; deduplicated by feature id."""
    from shapely.geometry import box
    x0, y0, x1, y1 = geom.bounds
    feats, seen = [], set()
    for xa in np.arange(x0, x1, TILE_DEG):
        for ya in np.arange(y0, y1, TILE_DEG):
            t = box(xa, ya, min(xa + TILE_DEG, x1), min(ya + TILE_DEG, y1))
            if not t.intersects(geom):
                continue
            off = 0
            while True:
                p = dict(geometry=",".join(f"{v}" for v in t.bounds), geometryType="esriGeometryEnvelope",
                         inSR=4326, spatialRel="esriSpatialRelIntersects", outFields="OBJECTID,FLD_ZONE,ZONE_SUBTY",
                         returnGeometry="true", outSR=4326, f="geojson", maxAllowableOffset=0.0001,
                         resultOffset=off, resultRecordCount=1000)
                d = _get_json(p)
                fs = d.get("features", [])
                for f in fs:
                    oid = f["properties"].get("OBJECTID", f.get("id"))
                    if oid is None or oid not in seen:          # keep only one copy of features duplicated across blocks
                        seen.add(oid)
                        feats.append(f)
                if len(fs) < 1000 and not d.get("properties", {}).get("exceededTransferLimit"):
                    break
                off += len(fs)
    return feats


def nfhl_fractions(geom):
    """Return {class: area share}, plus 'uncovered' (area not covered by the Reduced set)."""
    west, north, w, h = grid_for(geom, RES_FLOOD)
    tr = from_origin(west, north, RES_FLOOD, RES_FLOOD)
    m = mask_of(geom, west, north, w, h, RES_FLOOD)
    code = np.zeros((h, w), "uint8")           # 0 uncovered, 1 unshaded X, 2 shaded X, 3 D, 4 A/V; take the highest
    rank = {"C_or_X_unshaded": 1, "B_or_X_shaded": 2, "no_data": 3, "A_or_V": 4}
    feats = nfhl_features(geom)
    for f in feats:
        c = rank[flood_class(f["properties"].get("FLD_ZONE"), f["properties"].get("ZONE_SUBTY"))]
        if f.get("geometry"):
            lay = rasterize([(f["geometry"], c)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8")
            np.maximum(code, lay, out=code)
    tot = m.sum()
    inv = {0: "uncovered", 1: "C_or_X_unshaded", 2: "B_or_X_shaded", 3: "no_data", 4: "A_or_V"}
    return {inv[k]: float((code[m] == k).sum() / tot) for k in inv}, len(feats)


def wgi_us():
    vals = {}
    for ind in ("VA", "PV", "GE", "RQ", "RL", "CC"):
        d = retry(lambda: requests.get(WGI.format(f"GOV_WGI_{ind}.EST"), timeout=60).json())
        v = [r["value"] for r in d[1] if r["value"] is not None]
        vals[ind] = float(np.mean(v))
    return float(np.mean(list(vals.values()))), vals


def main():
    pids = sorted(f[:-5] for f in os.listdir(SHAPES) if f.endswith(".json"))
    carb = pd.read_csv("out/wu/carb_projects_116.csv")
    cache = f"{ROOT}/_cache_65.json"                  # resumable: completed projects are not recomputed
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    rows = []
    for k, pid in enumerate(pids, 1):
        if pid in done:
            rows.append(done[pid])
            continue
        geom = load_geom(pid)
        wf, n_whp = whp_fractions(geom)
        ff, n_fl = nfhl_fractions(geom)
        rows.append(dict(opr_id=pid, in_carb116=pid in set(carb.opr_id), n_whp_px=n_whp,
                         n_nfhl_features=n_fl, **{f"whp_{c}": wf.get(c, 0.0) for c in WHP_CLASS.values()},
                         **{f"nfhl_{c}": v for c, v in ff.items()}))
        done[pid] = rows[-1]
        json.dump(done, open(cache, "w"))
        print(f"{k:3d}/{len(pids)} {pid:10s} WHP 像元 {n_whp:6d}  洪水多边形 {n_fl:5d}  "
              f"A/V {ff['A_or_V']:.3f} 未覆盖 {ff['uncovered']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    wgi, parts = wgi_us()
    df["avg_wgi_2019_2023"] = wgi
    df.to_csv(OUT, index=False)
    L = ["=" * 76, "65 — ACR Risk Tool v2.0 的输入数据（按项目边界汇总）", "=" * 76,
         f"项目边界 {len(df)} 个（其中在 CARB 116 个项目里的 {int(df.in_carb116.sum())} 个）",
         f"WGI（美国，2019–2023 六项平均）{wgi:+.3f}；分项 " + "，".join(f"{k} {v:+.2f}" for k, v in parts.items()),
         "",
         "WHP 2023 分级面积占比（项目间中位 / 最大）："]
    for c in WHP_CLASS.values():
        L.append(f"  {c:13s} {df[f'whp_{c}'].median():.3f} / {df[f'whp_{c}'].max():.3f}")
    L += ["", "NFHL 分类面积占比（项目间中位 / 最大）："]
    for c in ("A_or_V", "B_or_X_shaded", "no_data", "C_or_X_unshaded", "uncovered"):
        L.append(f"  {c:16s} {df[f'nfhl_{c}'].median():.4f} / {df[f'nfhl_{c}'].max():.4f}")
    L += ["", "注：Reduced set 不含最低风险 X 区，「uncovered」既可能是最低风险区（0%）也可能未制图（5%）",
          "NIDRM pct_tbaloss 暂缺（只在 USFS 站点，本机 403）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
