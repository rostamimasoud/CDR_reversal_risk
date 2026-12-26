"""54 - replicate the inputs of Wu step 2: aggregate the 30 m / 100 m data to a 1/12-degree (about 8 km) grid on GEE.

Usage: set EE_PROJECT=<Google Cloud project id>; probe (check asset access, print bands and image counts); set WU_DOMAIN=conus or global (default conus); export [group|group@band ...] (submit Export.image.toDrive batches); status; wait; download (fetch from Drive to out/wu/gee_conus_8km.nc).

Prerequisite: a registered non-commercial GEE account and `earthengine authenticate`.

Why batches: interactive computePixels on 1x1-degree tiles for 22 annual-loss bands takes 73 s per tile and conus has about 1500 tiles; batch tasks compute server-side and export 1/12-degree GeoTIFFs to Drive.

Outputs per 1/12-degree cell (area fractions with the cell area as denominator, as the original): tc2000_mean, forest_frac (treecover2000 >= 10%), loss_all_YYYY (2001-2022), loss_nat_YYYY (removing pixels that GLC_FCS30D 2022 classes as cropland or impervious), managed_frac (Lesiv 2015 classes 31/32/40/53), agb_mean (ESA CCI AGB 2017, Mg/ha), biome (RESOLVE 2017), mat/map (ERA5-Land 2001-2022 mean temperature and precipitation; the original says ERA5 but GEE's ERA5 monthly only reaches 2020, so ERA5-Land is used).

Aggregation: 30 m -> 1/240 deg -> 1/12 deg, two-level reduceResolution(mean), avoiding the 65535-pixel limit."""
import os
import sys
import time
import numpy as np
import xarray as xr

# the region is chosen by WU_DOMAIN (conus | global); BOX is (W, S, E, N), aligned to the 1/12-degree global grid
DOMAINS = {
    "conus": dict(box=(-125.0, 24.0, -66.0, 50.0), nband=1,
                  groups=("static", "loss_all", "loss_nat", "other")),
    # southern edge -56 deg: the driver map only reaches -56 deg, no forest to its south.
    # globally only the cheap other group is exported; canopy and loss are exported at 0.01 deg by script 56 and aggregated locally.
    # Reason: with a 150 EECU-hour monthly non-commercial quota, conus static + loss_all already used 42.5,
    # and the 0.01-degree cumulative loss aggregated to 1/12-degree correlates 0.9993 with the yearly mean and has the same mean (the random forest only uses the mean).
    "global": dict(box=(-180.0, -56.0, 180.0, 80.0), nband=6, groups=("other",)),
}
DOMAIN = os.environ.get("WU_DOMAIN", "conus")
BOX = DOMAINS[DOMAIN]["box"]
NBAND = DOMAINS[DOMAIN]["nband"]           # split into longitude strips for export; a failed task only resubmits its strip
OUT = f"out/wu/gee_{DOMAIN}_8km.nc"
SUMMARY = f"out/summary_54_{DOMAIN}.txt"
RES = 1 / 12
YEARS = list(range(2001, 2023))

GFC = "UMD/hansen/global_forest_change_2022_v1_10"
GLC = "projects/sat-io/open-datasets/GLC-FCS30D/annual"
GFM = "projects/sat-io/open-datasets/GFM/FML_v3-2"
AGB = "projects/sat-io/open-datasets/ESA/ESA_CCI_AGB"
ECO = "RESOLVE/ECOREGIONS/2017"
ERA = "ECMWF/ERA5_LAND/MONTHLY_AGGR"

GLC_HUMAN = [10, 11, 12, 20, 190]
GFM_MANAGED = [31, 32, 40, 53]
# probe check (2026-10-30): each GLC annual image has 23 bands b1-b23 = 2000-2022;
# the AGB image is named CCI_BIOMASS_100m_AGB_2017_V6, bands AGB / SD; GFM single band b1
GLC_BAND_2022 = "b23"
AGB_YEAR = "_2017_"
AGB_BAND = "AGB"


def init():
    import ee
    proj = os.environ.get("EE_PROJECT")
    if not proj:
        sys.exit("请先设置环境变量 EE_PROJECT=<Google Cloud 项目 ID>")
    for k in range(5):                       # the proxy occasionally drops SSL; retry
        try:
            ee.Initialize(project=proj)
            return ee
        except Exception:
            if k == 4:
                raise
            time.sleep(15 * (k + 1))


def probe(ee):
    """List each asset's type, image count, band names and year information, to check the band constants."""
    for aid in (GFC, GLC, GFM, AGB, ECO, ERA):
        try:
            a = ee.data.getAsset(aid)
            kind = a.get("type")
            print(f"[OK] {aid}  {kind}")
            if kind == "IMAGE_COLLECTION":
                col = ee.ImageCollection(aid)
                n = col.size().getInfo()
                first = col.first()
                ids = col.aggregate_array("system:index").getInfo()[:30]
                print(f"     影像数 {n}  前几个 index {ids[:8]}")
                print(f"     首幅波段 {first.bandNames().getInfo()}")
                props = first.propertyNames().getInfo()
                print(f"     首幅属性 {[p for p in props if not p.startswith('system:')][:15]}")
            elif kind == "IMAGE":
                img = ee.Image(aid)
                print(f"     波段 {img.bandNames().getInfo()}")
                print(f"     投影 {img.projection().getInfo()}")
            else:
                fc = ee.FeatureCollection(aid)
                print(f"     要素数 {fc.size().getInfo()}  字段 {fc.first().propertyNames().getInfo()}")
        except Exception as e:
            print(f"[失败] {aid}: {type(e).__name__}: {str(e)[:200]}")


def grid(ee, res):
    return dict(crs="EPSG:4326", crsTransform=[res, 0, -180, 0, -res, 90])


def to_8km(ee, img, mid=1 / 240):
    """Two-level mean aggregation: native to 1/240 deg to 1/12 deg."""
    a = img.reduceResolution(ee.Reducer.mean(), maxPixels=65535).reproject(**grid(ee, mid))
    return a.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(**grid(ee, RES))


def build(ee):
    """Return {group: the 1/12-degree multi-band image}; request by group to lighten each computation."""
    gfc = ee.Image(GFC)
    prj = gfc.select("treecover2000").projection()
    tc = gfc.select("treecover2000").unmask(0)
    ly = gfc.select("lossyear").unmask(0)
    glc22 = ee.ImageCollection(GLC).mosaic().select(GLC_BAND_2022)
    human = glc22.remap(GLC_HUMAN, [1] * len(GLC_HUMAN), 0).unmask(0).reproject(prj)

    static = ee.Image.cat(tc.rename("tc2000_mean"),
                          tc.gte(10).rename("forest_frac"))
    groups = {"static": to_8km(ee, static.toFloat())}
    loss_all = ee.Image.cat([ly.eq(y - 2000).rename(f"loss_all_{y}") for y in YEARS])
    loss_nat = ee.Image.cat([ly.eq(y - 2000).And(human.Not()).rename(f"loss_nat_{y}") for y in YEARS])
    groups["loss_all"] = to_8km(ee, loss_all.toFloat())
    groups["loss_nat"] = to_8km(ee, loss_nat.toFloat())

    gfm = ee.Image(GFM)
    managed = gfm.remap(GFM_MANAGED, [1] * len(GFM_MANAGED), 0).unmask(0).rename("managed_frac")
    agb = (ee.ImageCollection(AGB).filter(ee.Filter.stringContains("system:index", AGB_YEAR))
           .mosaic().select(AGB_BAND).rename("agb_mean"))
    agb = agb.setDefaultProjection(ee.ImageCollection(AGB).first().projection())
    biome = (ee.FeatureCollection(ECO).filter(ee.Filter.notNull(["BIOME_NUM"]))
             .reduceToImage(["BIOME_NUM"], ee.Reducer.first()).rename("biome")
             .reproject(**grid(ee, RES)))
    era = ee.ImageCollection(ERA).filterDate("2001-01-01", "2023-01-01")
    mat = era.select("temperature_2m").mean().subtract(273.15).rename("mat")
    map_ = era.select("total_precipitation_sum").sum().multiply(1000 / len(YEARS)).rename("map")
    era_prj = ee.ImageCollection(ERA).first().projection()
    clim = (ee.Image.cat(mat, map_).setDefaultProjection(era_prj)
            .resample("bilinear").reproject(**grid(ee, RES)))
    groups["other"] = ee.Image.cat(
        to_8km(ee, managed.toFloat().setDefaultProjection(gfm.projection())),
        to_8km(ee, agb.toFloat()), biome.toFloat(), clim.toFloat())
    return groups



DRIVE_FOLDER = f"wu_{DOMAIN}_8km"             # the export folder under Google Drive
TASKS = f"out/wu/gee_tasks_{DOMAIN}.json"
TIF_DIR = f"out/wu/gee_tif_{DOMAIN}"
GROUPS = DOMAINS[DOMAIN]["groups"]
SHARD = 32        # computation shard (output cells): 32 x 1/12 deg ~ 2.7 deg, about 1e8 30 m pixels < 2^31


def strips():
    """Split BOX into NBAND longitude strips; return [(id, (W, S, E, N)), ...]."""
    x0, y0, x1, y1 = BOX
    w = (x1 - x0) / NBAND
    return [(i, (x0 + i * w, y0, x0 + (i + 1) * w, y1)) for i in range(NBAND)]


def export(ee, names=None):
    """Submit one Export.image.toDrive batch task per group per longitude strip, on the global 1/12-degree grid.
    The project is registered as non-commercial but has no asset root, so toAsset has nowhere to write and
    Drive is used. With names empty all groups of the region are submitted; a group name (static) or a single
    task name (loss_all@b3) resubmits only those. At the default shardSize 256 a shard is about 21 deg and
    one reduceResolution over 7e9 30 m pixels fails."""
    import json
    groups = build(ee)
    rec = json.load(open(TASKS)) if os.path.exists(TASKS) else {"tasks": {}, "bands": {}}
    want = names or GROUPS
    for g in GROUPS:
        for i, box in strips():
            key = f"{g}@b{i}" if NBAND > 1 else g
            if g not in want and key not in want:
                continue
            stem = f"wu_{DOMAIN}_{g}" + (f"_b{i}" if NBAND > 1 else "")
            task = ee.batch.Export.image.toDrive(
                image=groups[g], description=stem, folder=DRIVE_FOLDER, fileNamePrefix=stem,
                region=ee.Geometry.Rectangle(list(box), "EPSG:4326", False), crs="EPSG:4326",
                crsTransform=[RES, 0, -180, 0, -RES, 90], maxPixels=1e11, shardSize=SHARD,
                fileFormat="GeoTIFF")
            task.start()
            rec["tasks"][key] = task.id
            rec["bands"][g] = groups[g].bandNames().getInfo()
            print(f"已提交 {key}: {task.id}", flush=True)
    os.makedirs(os.path.dirname(TASKS), exist_ok=True)
    with open(TASKS, "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)


def task_states(ee):
    import json
    ids = json.load(open(TASKS))["tasks"]
    return {n: ee.data.getTaskStatus(t)[0] for n, t in ids.items()}


def wait(ee, every=120):
    """Poll until all tasks reach a terminal state; network errors only retry, not end."""
    while True:
        try:
            st = task_states(ee)
        except Exception as e:
            print(f"{time.strftime('%m-%d %H:%M:%S')} 查询失败，重试：{type(e).__name__}", flush=True)
            time.sleep(60)
            continue
        cnt = {}
        for s in st.values():
            cnt[s["state"]] = cnt.get(s["state"], 0) + 1
        print(f"{time.strftime('%m-%d %H:%M:%S')} {cnt}", flush=True)
        if all(s["state"] in ("COMPLETED", "FAILED", "CANCELLED") for s in st.values()):
            for n, s in st.items():
                if s["state"] != "COMPLETED":
                    print(f"  {n}: {s['state']} {s.get('error_message', '')}")
            return all(s["state"] == "COMPLETED" for s in st.values())
        time.sleep(every)


def status(ee):
    for name, s in task_states(ee).items():
        t0, t1 = s.get("start_timestamp_ms"), s.get("update_timestamp_ms")
        run = f"{(t1 - t0) / 60000:6.1f} min" if t0 and t1 else ""
        eecu = s.get("batch_eecu_usage_seconds", 0) / 3600
        print(f"{name:12s} {s['state']:10s} {run}  EECU-h {eecu:6.2f}  {s.get('error_message', '')}")


def retry(fn, n=5):
    for k in range(n):
        try:
            return fn()
        except Exception:
            if k == n - 1:
                raise
            time.sleep(15 * (k + 1))


def drive_fetch(prefix=None):
    """Download the exported GeoTIFFs from Drive to TIF_DIR using the earthengine credentials (with Drive access).
    For same-named files take the newest (resubmitted tasks leave residue or duplicates). Large images are
    split by Drive into <name>-0000000000-0000000000.tif shards and are all downloaded."""
    import json
    import requests
    from ee import oauth
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    prefix = prefix or f"wu_{DOMAIN}_"
    c = Credentials(None, **oauth.get_credentials_arguments())
    retry(lambda: c.refresh(Request()))
    h = {"Authorization": f"Bearer {c.token}"}
    api = "https://www.googleapis.com/drive/v3/files"
    os.makedirs(TIF_DIR, exist_ok=True)
    q = (f"name contains '{prefix}' and mimeType != 'application/vnd.google-apps.folder' "
         "and trashed = false")
    files, token = [], None
    while True:
        prm = {"q": q, "fields": "nextPageToken,files(id,name,size,createdTime)",
               "orderBy": "createdTime desc", "pageSize": 1000}
        if token:
            prm["pageToken"] = token
        r = retry(lambda: requests.get(api, headers=h, timeout=60, params=prm).json())
        files += r.get("files", [])
        token = r.get("nextPageToken")
        if not token:
            break
    latest = {}
    for f in files:
        latest.setdefault(f["name"], f)
    for name, f in sorted(latest.items()):
        dst = os.path.join(TIF_DIR, name)
        if os.path.exists(dst) and os.path.getsize(dst) == int(f.get("size", -1)):
            continue
        def get():
            with requests.get(f"{api}/{f['id']}", headers=h, params={"alt": "media"},
                              timeout=600, stream=True) as r:
                r.raise_for_status()
                with open(dst + ".part", "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            os.replace(dst + ".part", dst)
        retry(get)
        print(f"下载 {name}  {os.path.getsize(dst)/1e6:.1f} MB", flush=True)
    return json.load(open(TASKS))["bands"]


def mosaic(group, nb):
    """Mosaic all GeoTIFFs of a group in TIF_DIR into the BOX grid by their geotransforms."""
    import glob
    import rasterio
    x0, y0, x1, y1 = BOX
    nx, ny = round((x1 - x0) / RES), round((y1 - y0) / RES)
    out = np.full((nb, ny, nx), np.nan, "float32")
    stem = f"wu_{DOMAIN}_{group}"
    files = [f for f in glob.glob(os.path.join(TIF_DIR, stem + "*.tif"))
             if os.path.basename(f)[len(stem):len(stem) + 1] in ("", ".", "_", "-")]
    for f in files:
        with rasterio.open(f) as src:
            t = src.transform
            assert abs(t.a - RES) < 1e-9 and abs(t.e + RES) < 1e-9, f"{f} 分辨率 {t}"
            c0, r0 = round((t.c - x0) / RES), round((y1 - t.f) / RES)
            assert abs(t.c - (x0 + c0 * RES)) < 1e-6 and abs(t.f - (y1 - r0 * RES)) < 1e-6, f"{f} 未对齐"
            a = src.read().astype("float32")
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
        rr, cc = slice(max(r0, 0), min(r0 + a.shape[1], ny)), slice(max(c0, 0), min(c0 + a.shape[2], nx))
        sub = a[:, rr.start - r0:rr.stop - r0, cc.start - c0:cc.stop - c0]
        cur = out[:, rr, cc]
        out[:, rr, cc] = np.where(np.isnan(cur), sub, cur)
    return out, len(files)


def download(ee):
    """Fetch all GeoTIFFs of the region from Drive, mosaic by geotransform, write NetCDF and summary."""
    bands = drive_fetch()
    x0, y0, x1, y1 = BOX
    nx, ny = round((x1 - x0) / RES), round((y1 - y0) / RES)
    lon = x0 + RES * (np.arange(nx) + 0.5)
    lat = y1 - RES * (np.arange(ny) + 0.5)
    ds = xr.Dataset(coords={"lat": lat, "lon": lon})
    for g in GROUPS:
        arr, nf = mosaic(g, len(bands[g]))
        bs = bands[g]
        if g.startswith("loss_"):
            ds[g] = (("year", "lat", "lon"), arr)
            ds = ds.assign_coords(year=YEARS)
        else:
            for k, b in enumerate(bs):
                ds[b] = (("lat", "lon"), arr[k])
        print(f"拼入 {g}: {nf} 个文件，{arr.shape[0]} 个波段", flush=True)
    ds.attrs.update(box=str(BOX), res="1/12 deg", gfc="v1.10 (2001-2022, as in Wu et al.)",
                    source="GEE: " + ", ".join((GFC, GLC, GFM, AGB, ECO, ERA)))
    ds.to_netcdf(OUT, encoding={k: {"zlib": True} for k in ds.data_vars})

    forest = ds.tc2000_mean > 10
    ra = ds.loss_all.mean("year").where(forest)
    L = ["=" * 76, f"54 — GEE 聚合结果（{DOMAIN}，1/12°）", "=" * 76,
         f"输出 {OUT}  {dict(ds.sizes)}",
         f"林地格点（格点平均树冠 > 10%）{int(forest.sum())} 个；其中林地面积分数中位 "
         f"{float(ds.forest_frac.where(forest).median()):.2f}",
         f"重度经营（managed_frac > 15%）{int((ds.managed_frac.where(forest) > 0.15).sum())} 个",
         f"年均损失率（格点面积分母，林地格点中位）：全部 {float(ra.median())*100:.3f} %/yr"]
    if "loss_nat" in ds:
        rn = ds.loss_nat.mean("year").where(forest)
        L += [f"去土地利用转换（GLC）后 {float(rn.median())*100:.3f} %/yr；"
              f"去掉的损失比例（总量）{1 - float(rn.sum() / ra.sum()):.1%}"]
    L += [f"缺测格点（林地内）：树冠外各量 AGB {int((ds.agb_mean.isnull() & forest).sum())}，"
          f"MAT {int((ds['mat'].isnull() & forest).sum())}，"
          f"biome {int((ds.biome.isnull() & forest).sum())}，"
          f"逐年损失 {int((ds.loss_all.isnull().any('year') & forest).sum())}"]
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    ee = init()
    if mode == "export":
        export(ee, sys.argv[2:])
    elif mode == "wait":
        sys.exit(0 if wait(ee) else 1)
    else:
        {"probe": probe, "status": status, "download": download}[mode](ee)
