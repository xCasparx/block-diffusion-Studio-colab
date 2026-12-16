#!/bin/bash
# 把本地工作室发成公网链接（localhost.run 隧道）
#
#   bash deploy.sh [port]
#
# 注意：隧道域名会轮换（免费层），脚本会把 URL 打出来。
#       本地 server 和隧道都要一直活着，链接才有效。
set -e
PORT=${1:-8071}

echo "[1] 起本地 server (:$PORT)"
python3 "$(dirname "$0")/webapp/server.py" --port "$PORT" > /tmp/studio-server.log 2>&1 &
SERVER_PID=$!
sleep 2

if ! curl -s --max-time 5 --noproxy "*" -o /dev/null "http://127.0.0.1:$PORT/health"; then
  echo "✗ server 没起来，看 /tmp/studio-server.log"; kill $SERVER_PID 2>/dev/null; exit 1
fi

echo "[2] 开 localhost.run 隧道（断了自动重连）"
# 免费层空閒会 tunnel activity timeout 被踢 → 循环重连
(
  while true; do
    ssh -R 80:localhost:$PORT -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
        nokey@localhost.run > /tmp/studio-tunnel.log 2>&1
    sleep 2
  done
) &
TUNNEL_PID=$!
sleep 8

URL=$(grep -oE "[a-z0-9]+\.app\.lhr\.life" /tmp/studio-tunnel.log | tail -1)
if [ -z "$URL" ]; then
  echo "✗ 没拿到隧道 URL，看 /tmp/studio-tunnel.log"; kill $TUNNEL_PID $SERVER_PID 2>/dev/null; exit 1
fi

echo
echo "✓ 公网链接: https://$URL"
echo "  （免费层域名会轮换、请求限速；测的时候用 curl --noproxy '*'）"
echo "  域名变了就看: grep -oE '[a-z0-9]+\\.app\\.lhr\\.life' /tmp/studio-tunnel.log | tail -1"
echo "  停止: kill $SERVER_PID $TUNNEL_PID"
wait $SERVER_PID
