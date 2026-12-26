#!/usr/bin/env bash
# Re-download the single Czech file. Three changes:
#   1. use the /files/ endpoint (not /api/records/)
#   2. record the curl exit code to tell a dropped connection from other causes
#   3. keep resume, but judge progress by size each round; switch endpoint after three rounds without progress
cd "$(dirname "$0")" || exit 1

F="czechia.zip"
WANT=$(node -e "const m=require('./efda_meta.json');console.log(m.files.find(x=>x.key==='$F').size)")
WANT_MD5=$(node -e "const m=require('./efda_meta.json');console.log(m.files.find(x=>x.key==='$F').checksum.replace('md5:',''))")

U1="https://zenodo.org/api/records/13333034/files/$F/content"
U2="https://zenodo.org/records/13333034/files/$F?download=1"

STALL=0
for i in $(seq 1 80); do
  HAVE=$(stat -c %s "$F" 2>/dev/null || echo 0)

  if [ "$HAVE" -ge "$WANT" ] 2>/dev/null; then
    GOT=$(md5sum "$F" | awk '{print $1}')
    if [ "$GOT" = "$WANT_MD5" ]; then
      echo "$(date +%H:%M:%S) 完成，MD5 通过"
      exit 0
    fi
    echo "$(date +%H:%M:%S) 体积够但 MD5 不符，清空重来"
    rm -f "$F"; HAVE=0; STALL=0
  fi

  # switch endpoint after three rounds without progress
  if [ "$STALL" -ge 3 ]; then
    URL="$U2"; TAG="备用端点"
  else
    URL="$U1"; TAG="主端点"
  fi

  curl -sL --max-time 5400 --retry 15 --retry-delay 20 --retry-all-errors \
       --speed-time 120 --speed-limit 2048 \
       -C - "$URL" -o "$F"
  RC=$?

  NOW=$(stat -c %s "$F" 2>/dev/null || echo 0)
  GAIN=$(( (NOW - HAVE) / 1048576 ))
  echo "$(date +%H:%M:%S) 轮 $i [$TAG] 退出码=$RC 增量=${GAIN}MiB 累计=$(( NOW / 1048576 ))/$(( WANT / 1048576 ))MiB"

  if [ "$GAIN" -lt 5 ]; then STALL=$((STALL+1)); else STALL=0; fi
  sleep 15
done
echo "放弃"
