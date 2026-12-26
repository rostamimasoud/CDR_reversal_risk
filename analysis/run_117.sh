#!/usr/bin/env bash
# after the AIM SSP3-7.0 download completes: 117a (hazard) then 117 (5 regions x 1000, adding land use)
cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-python}"
for i in $(seq 1 1440); do
  grep -q "^DONE\|^INCOMPLETE" out/log_fetch_aim.txt 2>/dev/null && break
  sleep 10
done
if grep -q "^DONE" out/log_fetch_aim.txt; then
  "$PY" 117a_luh2_ssp370.py > out/log_117a.txt 2>&1
  echo "EXIT117a $?" >> out/log_117a.txt
fi
"$PY" 117_multi_region_landuse.py > out/log_117.txt 2>&1
echo "EXIT $?" >> out/log_117.txt
