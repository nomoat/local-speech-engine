#!/bin/sh
# Run on the Mac. Starts the server on a Linux host over SSH and forwards a loopback port to it.
# usage: linux/start.sh <ssh host> <checkout on that host> [streaming threads] [second-pass threads]
# Stop it with linux/stop.sh. The server also ends when the SSH connection does.
set -eu
[ $# -ge 2 ] || { sed -n '2,4p' "$0" >&2; exit 2; }
host=$1 folder=$2 port=${ASR_PORT:-18760}
cd "$(dirname "$0")"
umask 077
trap 'rm -f .token' EXIT
openssl rand -hex 32 > .token
# The token goes over stdin and is not stored on the host. A closed stdin stops the server.
rm -f .stdin; mkfifo .stdin; exec 3<>.stdin; rm -f .stdin; cat .token >&3
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L "127.0.0.1:$port:127.0.0.1:$port" "$host" \
    "cd $folder && export XDG_RUNTIME_DIR=/run/user/\$(id -u) ASR_THREADS=${3:-4} NS_THREADS=${4:-12} &&
     exec systemd-run --user --scope -q --unit=asr-server-$port -p MemoryMax=8G -p CPUQuota=1600% -p CPUWeight=20 \
         nice -n 5 linux/.venv/bin/python linux/server.py $port" <&3
