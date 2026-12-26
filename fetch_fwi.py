"""Download the CEMS fire weather index historical data (ERA5-driven, GEFF v4.1) year by year: Fire Weather Index, daily, 0.25 deg, global.

Dataset  cems-fire-historical-v1, on the Copernicus EWDS (not CDS); the account and key are the same as CDS, read from ~/.cdsapirc, with the address set to EWDS.
Output    raw/CEMS_FWI/fwi_<year>.grib; write .part first, rename after checking the daily message count, skip completed years.
Usage     python fetch_fwi.py test           download a single day (2020-01-01) to check authentication and format
          python fetch_fwi.py 1997 2022       download year by year
A full-year request that is rejected falls back to monthly requests and reassembles them."""
import os
import sys
import time
import calendar
import cdsapi
import eccodes

URL = "https://ewds.climate.copernicus.eu/api"
DATASET = "cems-fire-historical-v1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "CEMS_FWI")
LOG = f"{OUT}/fetch_fwi.log"
BASE = dict(product_type=["reanalysis"], variable=["fire_weather_index"],
            dataset_type="consolidated_dataset", system_version=["4_1"],
            grid="0.25/0.25", data_format="grib")
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_key():
    path = os.path.expanduser("~/.cdsapirc")
    for line in open(path, encoding="utf-8"):
        if line.strip().startswith("key:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(f"{path} 里没有 key: 一行")


def n_messages(path):
    n = 0
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                return n
            eccodes.codes_release(h)
            n += 1


def retrieve(client, req, target, expect):
    part = target + ".part"
    if os.path.exists(part):
        os.remove(part)
    client.retrieve(DATASET, req, part)
    n = n_messages(part)
    if n != expect:
        raise RuntimeError(f"{os.path.basename(target)}：消息数 {n}，应为 {expect}")
    os.replace(part, target)
    return n


def fetch_year(client, y):
    target = f"{OUT}/fwi_{y}.grib"
    ndays = 366 if calendar.isleap(y) else 365
    if os.path.exists(target):
        log(f"{y} 已存在，跳过")
        return
    t = time.time()
    try:
        retrieve(client, dict(BASE, year=[str(y)], month=MONTHS, day=DAYS), target, ndays)
    except Exception as e:
        if "too large" not in str(e).lower() and "cost" not in str(e).lower() and "limit" not in str(e).lower():
            raise
        log(f"{y} 整年请求被拒（{str(e)[:120]}），改为逐月")
        parts = []
        for m in range(1, 13):
            pm = f"{OUT}/fwi_{y}_{m:02d}.grib"
            if not os.path.exists(pm):
                retrieve(client, dict(BASE, year=[str(y)], month=[f"{m:02d}"], day=DAYS), pm,
                         calendar.monthrange(y, m)[1])
            parts.append(pm)
        with open(target + ".part", "wb") as w:
            for pm in parts:
                w.write(open(pm, "rb").read())
        if n_messages(target + ".part") != ndays:
            raise RuntimeError(f"{y} 拼接后消息数不对")
        os.replace(target + ".part", target)
        for pm in parts:
            os.remove(pm)
    log(f"{y} 完成，{os.path.getsize(target) / 1e6:.0f} MB，{(time.time() - t) / 60:.1f} 分钟")


def main():
    os.makedirs(OUT, exist_ok=True)
    client = cdsapi.Client(url=URL, key=read_key(), quiet=True, progress=False)
    if sys.argv[1:2] == ["test"]:
        target = f"{OUT}/test_20200101.grib"
        n = retrieve(client, dict(BASE, year=["2020"], month=["01"], day=["01"]), target, 1)
        log(f"测试通过：{target}，{n} 条消息，{os.path.getsize(target) / 1e6:.1f} MB")
        return
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    for y in range(y0, y1 + 1):
        for attempt in range(1, 4):
            try:
                fetch_year(client, y)
                break
            except Exception as e:
                log(f"{y} 第 {attempt} 次失败：{str(e)[:300]}")
                if attempt == 3:
                    log(f"{y} 放弃，继续下一年")
                else:
                    time.sleep(120)
    log("DONE")


if __name__ == "__main__":
    main()
