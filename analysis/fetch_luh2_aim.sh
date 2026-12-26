#!/usr/bin/env bash
# LUH2 v2f AIM SSP3-7.0 transition file (1.43 GB): the server throttles to about 40 KB/s per connection, so download in 8 parallel segments and reassemble. Resumable.
U="https://luh.umd.edu/LUH2/LUH2_v2f/AIM/multiple-transitions_input4MIPs_landState_ScenarioMIP_UofMD-AIM-ssp370-2-1-f_gn_2015-2100.nc"
cd "$(dirname "$0")" || exit 1
D="../luh2"
OUT="$D/transitions_AIM-ssp370.nc"
N=8
SIZE=$(curl -sI -m 30 "$U" | grep -i content-length | tr -dc 0-9)
STEP=$(( (SIZE + N - 1) / N ))
mkdir -p "$D/aim_parts"
for k in $(seq 0 $((N - 1))); do
  a=$((k * STEP)); b=$(( (k + 1) * STEP - 1 )); [ $b -ge $SIZE ] && b=$((SIZE - 1))
  P="$D/aim_parts/part$k"
  (
    for try in 1 2 3 4 5 6 7 8 9 10; do
      have=$( [ -f "$P" ] && stat -c %s "$P" || echo 0 )
      need=$((b - a + 1))
      [ "$have" -ge "$need" ] && break
      curl -s -m 7200 -r $((a + have))-$b "$U" >> "$P"
    done
  ) &
done
wait
total=0
for k in $(seq 0 $((N - 1))); do total=$((total + $(stat -c %s "$D/aim_parts/part$k"))); done
if [ "$total" -eq "$SIZE" ]; then
  cat $(for k in $(seq 0 $((N - 1))); do echo "$D/aim_parts/part$k"; done) > "$OUT" && rm -rf "$D/aim_parts" && echo "DONE $SIZE"
else
  echo "INCOMPLETE $total / $SIZE"
fi
