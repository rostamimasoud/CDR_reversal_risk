#!/usr/bin/env bash
# NAFI (North Australian fire information, Charles Darwin University) 250 m MODIS fire-history product.
# Sec. 4.1: the Geoscience Australia fire data do not cover the Northern Territory, which NAFI fills in.
# NAFI does not offer yearly fire downloads, only the cumulative products "fire frequency 2000-Y" and "year last burnt",
# so yearly fire is obtained by differencing adjacent-year cumulative products (2010-2025), see analysis/63_nafi_annual.py.
# Resume with Content-Length checks; incomplete files are resumed until complete.
cd "$(dirname "$0")/nafi" || exit 1
B="https://firenorth.org.au/nafi3/"
LOG=../nafi_dl_late.log
: > "$LOG"
while read -r p; do
  f=$(basename "$p" | sed 's/ /_/g')
  u="$B$(echo "$p" | sed 's/ /%20/g')"
  size=$(curl -sI --max-time 60 "$u" | grep -i content-length | awk '{print $2}' | tr -d '\r')
  for k in $(seq 1 30); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ -n "$size" ] && [ "$have" = "$size" ] && break
    # set HTTPS_PROXY / HTTP_PROXY when a proxy is needed (curl reads them automatically)
    curl -s -L --max-time 900 -C - -o "$f" "$u"
    sleep 3
  done
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$have" = "$size" ] && unzip -tq "$f" >/dev/null 2>&1; then st=OK; else st=FAIL; fi
  echo "$(date +%m-%d_%H:%M) $st $have/$size $f" >> "$LOG"
done < list_late.txt
echo "NAFI_DONE $(date +%m-%d_%H:%M)" >> "$LOG"
