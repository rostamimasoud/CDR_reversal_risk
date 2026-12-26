#!/usr/bin/bash
# global: the other group (low quota), merge, then the random forest; stop on any step failure
# EE_PROJECT (Google Cloud project id) must be set beforehand; set HTTPS_PROXY / HTTP_PROXY when a proxy is needed
cd "$(dirname "$0")" || exit 1
: "${EE_PROJECT:?set EE_PROJECT to the Google Cloud project id used for Earth Engine}"
export EE_PROJECT WU_DOMAIN=global PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY="${PY:-python}"
for k in 1 2 3; do
  $PY -W ignore 58_wu_gfc_local.py export_other >> log/58_other.log 2>&1 && break
  echo "export_other 第 $k 次退出，重试" >> log/58_other.log; sleep 60
done
n=$(ls ../raw/GFC_v110/other_cheap/*.npz | wc -l); echo "other 瓦片 $n" >> log/58_other.log
[ "$n" -eq 504 ] || exit 1
$PY -W ignore 58_wu_gfc_local.py merge > log/58_merge.log 2>&1 || exit 2
$PY -W ignore 55_wu_hazard_rf.py gfw > log/55_global_gfw.log 2>&1 || exit 3
echo ALL_DONE >> log/58_other.log
