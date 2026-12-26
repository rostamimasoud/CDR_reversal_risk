#!/usr/bin/env bash
# LUH2 v2f: transitions for three scenarios (land-use transfer rate = driver of the reversal hazard)
# IMAGE=SSP1-2.6 (low) / MESSAGE=SSP2-4.5 (mid) / MAGPIE=SSP5-8.5 (high), the three scenarios of Sec. 4.3
cd "$(dirname "$0")" || exit 1
mkdir -p luh2

B="https://luh.umd.edu/LUH2/LUH2_v2f"
P="multiple-transitions_input4MIPs_landState_ScenarioMIP_UofMD"

declare -A S=(
  ["IMAGE"]="IMAGE-ssp126"
  ["MESSAGE"]="MESSAGE-ssp245"
  ["MAGPIE"]="MAGPIE-ssp585"
)

for dir in "${!S[@]}"; do
  tag="${S[$dir]}"
  f="${P}-${tag}-2-1-f_gn_2015-2100.nc"
  curl -sL --max-time 10800 --retry 5 --retry-delay 10 -C - \
    "$B/$dir/$f" -o "luh2/transitions_${tag}.nc" &
done

wait
echo "LUH2_DONE $(date +%H:%M:%S)"
ls -la luh2/ | awk '{printf "%8.2f GB  %s\n", $5/1073741824, $9}'
