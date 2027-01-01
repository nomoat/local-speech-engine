#!/bin/sh
# Run on the Mac. Closes the connection of linux/start.sh, which also ends the server.
# usage: linux/stop.sh
port=${ASR_PORT:-18760}
pkill -TERM -f "ssh -o ExitOnForwardFailure=yes .*-L 127.0.0.1:$port:127.0.0.1:$port" || echo "No connection on port $port"
rm -f "$(dirname "$0")/.token"
