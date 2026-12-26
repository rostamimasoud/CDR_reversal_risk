"""Download ISIMIP3b total burned area (burntarea-total, monthly) for the climate response of the fire hazard and the estimate of sigma.

Source: data.isimip.org API; burntarea with pft = total under the ISIMIP3b/OutputData/biomes and fire subtrees.
Choice: monthly timestep; sens = default (CO2 follows the scenario); soc prefers 2015soc (future) and histsoc (historical), else the model's only variant.
        Scenarios historical, ssp126, ssp370, ssp585 (picontrol is skipped).
Output: raw/ISIMIP3b_fire/<model>/<file>.nc; write .part first, rename once the size matches the API, skip existing files.
Usage: python fetch_isimip_fire.py list   list the files and total size
       python fetch_isimip_fire.py         download"""
import os
import sys
import time
import requests

API = "https://data.isimip.org/api/v1/datasets/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "ISIMIP3b_fire")
LOG = f"{OUT}/fetch.log"
SCEN = ("historical", "ssp126", "ssp370", "ssp585")
SOC_PREF = ("2015soc", "histsoc")
WORKERS = 4


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def catalog(s):
    rows = []
    for tree in ("ISIMIP3b/OutputData/biomes", "ISIMIP3b/OutputData/fire"):
        url, p = API, dict(tree=tree, variable="burntarea", page_size=500)
        while url:
            d = s.get(url, params=p, timeout=120).json()
            url, p = d.get("next"), None
            for x in d["results"]:
                sp = x["specifiers"]
                if sp.get("pft") not in (None, "total") or sp.get("time_step") != "monthly":
                    continue
                if sp.get("climate_scenario") not in SCEN or sp.get("sens_scenario", "default") != "default":
                    continue
                for f in x["files"]:
                    rows.append(dict(model=sp.get("model"), gcm=sp.get("climate_forcing"), scen=sp.get("climate_scenario"),
                                     soc=sp.get("soc_scenario"), name=f["name"], size=f["size"], url=f["file_url"]))
    keep = {}
    for r in rows:                                       # keep one soc per (model, climate model, scenario, time period)
        k = (r["model"], r["gcm"], r["scen"], r["name"].split("_")[-2:][0] if r["name"].count("_") > 3 else r["name"])
        old = keep.get(k)
        rank = lambda q: SOC_PREF.index(q["soc"]) if q["soc"] in SOC_PREF else 9
        if old is None or rank(r) < rank(old):
            keep[k] = r
    return sorted(keep.values(), key=lambda r: (r["model"], r["gcm"], r["scen"], r["name"]))


def main():
    os.makedirs(OUT, exist_ok=True)
    s = requests.Session()
    s.trust_env = False
    files = catalog(s)
    tot = sum(f["size"] for f in files)
    if sys.argv[1:2] == ["list"]:
        for f in files:
            print(f"{f['model']:18s} {f['gcm']:14s} {f['scen']:10s} {f['soc']:10s} {f['size'] / 1e6:7.0f} MB  {f['name']}")
        print(f"共 {len(files)} 个文件，{tot / 1e9:.1f} GB")
        return
    log(f"开始：{len(files)} 个文件，{tot / 1e9:.1f} GB（{WORKERS} 路并行）")
    from concurrent.futures import ThreadPoolExecutor

    def one(args):
        k, f = args
        d = f"{OUT}/{f['model']}"
        os.makedirs(d, exist_ok=True)
        target = f"{d}/{f['name']}"
        if os.path.exists(target) and os.path.getsize(target) == f["size"]:
            return
        ss = requests.Session()
        ss.trust_env = False
        for attempt in range(1, 6):
            try:
                t0 = time.time()
                with ss.get(f["url"], stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(target + ".part", "wb") as w:
                        for chunk in r.iter_content(1 << 20):
                            w.write(chunk)
                if os.path.getsize(target + ".part") != f["size"]:
                    raise RuntimeError(f"大小 {os.path.getsize(target + '.part')} ≠ {f['size']}")
                os.replace(target + ".part", target)
                log(f"{k:3d}/{len(files)} {f['name']} {f['size'] / 1e6:.0f} MB {(time.time() - t0) / 60:.1f} 分钟")
                return
            except Exception as e:
                log(f"{k:3d}/{len(files)} {f['name']} 第 {attempt} 次失败：{str(e)[:150]}")
                time.sleep(30 * attempt)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, enumerate(files, 1)))
    log("DONE")


if __name__ == "__main__":
    main()
