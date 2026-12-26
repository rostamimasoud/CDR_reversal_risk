"""Download the fire-regime layers from the LANDFIRE Product Service (LFPS, the new /api interface): LF2016_FRI (mean fire return interval) and LF2016_PFS (fire severity proportions).
Usage: python fetch_landfire.py <W> <S> <E> <N> <resolution m, a multiple of 30> <output dir>
The API requires an email: a generic placeholder is used and no personal information is sent. Asynchronous task: submit, poll status, download and unpack the outputFile."""
import io
import os
import sys
import time
import zipfile
import requests

API = "https://lfps.usgs.gov/api/job"
LAYERS = os.environ.get("LF_LAYERS", "LF2016_FRI;LF2016_PFS")
EMAIL = "noreply@example.com"


def main():
    w, s, e, n, res, out = sys.argv[1:7]
    os.makedirs(out, exist_ok=True)
    p = dict(Email=EMAIL, Layer_List=LAYERS, Area_of_Interest=f"{w} {s} {e} {n}", Output_Projection="4326", Resample_Resolution=res)
    r = requests.get(f"{API}/submit", params=p, timeout=60).json()
    jid = r.get("jobId")
    print("job", jid, "" if jid else r, flush=True)
    if not jid:
        sys.exit(1)
    while True:
        time.sleep(10)
        st = requests.get(f"{API}/status", params=dict(JobId=jid), timeout=60).json()
        print(st.get("status"), st.get("queuePosition"), flush=True)
        if st.get("status") in ("Succeeded", "Failed", "Canceled", "Cancelled"):
            break
    if st.get("status") != "Succeeded":
        print([m["description"] for m in st.get("messages", [])[-5:]])
        sys.exit(2)
    z = requests.get(st["outputFile"], timeout=1200).content
    zipfile.ZipFile(io.BytesIO(z)).extractall(out)
    print("saved", os.listdir(out))


if __name__ == "__main__":
    main()
