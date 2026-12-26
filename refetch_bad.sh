#!/usr/bin/env bash
# Re-download the two files whose MD5 does not match. Do not use -C - resume: the corruption comes from bad bytes written by the resume.
# Each round downloads the whole file from scratch, checks MD5 immediately, and retries on a mismatch.
cd "$(dirname "$0")" || exit 1

for f in czechia.zip slovenia.zip; do
(
  WANT_MD5=$(node -e "const m=require('./efda_meta.json');console.log(m.files.find(x=>x.key==='$f').checksum.replace('md5:',''))")
  URL=$(node geturl.js "$f")

  for i in $(seq 1 15); do
    rm -f "$f"
    curl -sL --max-time 5400 --retry 10 --retry-delay 15 --retry-all-errors "$URL" -o "$f"
    GOT=$(md5sum "$f" 2>/dev/null | awk '{print $1}')
    if [ "$GOT" = "$WANT_MD5" ]; then
      echo "$(date +%H:%M:%S) $f MD5 通过（第 $i 轮）"
      exit 0
    fi
    echo "$(date +%H:%M:%S) $f 第 $i 轮 MD5 不符，重下"
    sleep 10
  done
  echo "$(date +%H:%M:%S) $f 放弃"
) &
done

wait
echo "REFETCH_DONE $(date +%H:%M:%S)"
