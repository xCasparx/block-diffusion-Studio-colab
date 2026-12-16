#!/bin/bash
# 打印当前公网链接（localhost.run 免费层域名会轮换 —— 旧链接 502 就是这个原因）
for f in /tmp/serveo2.log /tmp/tunnel3.log /tmp/studio-tunnel.log /tmp/tunnel.log; do
  [ -f "$f" ] || continue
  u=$(tr -d '\000' < "$f" | grep -oE "[a-z0-9.-]+\.(app\.lhr\.life|serveousercontent\.com)" | tail -1)
  [ -n "$u" ] && { echo "https://$u"; exit 0; }
done
echo "没找到隧道域名（隧道没跑？先 bash deploy.sh）" >&2
exit 1
