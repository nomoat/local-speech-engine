#!/bin/sh
# Give the service a name of its own, with keys. Run it on a Google Cloud machine that has a cloudflared login.
# usage: linux/cloud-run/gate-setup.sh <name> <host name> <Cloud Run URL> <port> < key-file
#   linux/cloud-run/gate-setup.sh my-asr my-asr.example.com https://my-asr-xyz.a.run.app 18765 < keys
# Makes one tunnel, one DNS name and two systemd user services. A DNS name that exists stops the script.
# Files: ~/.config/<name>/. Change ~/.config/<name>/keys to add or remove a person. No restart is needed.
set -eu
[ $# -eq 4 ] || { sed -n '3,6p' "$0" >&2; exit 2; }
name=$1 host=$2 service=$3 port=$4 folder=$HOME/.config/$1 units=$HOME/.config/systemd/user
[ ! -e "$folder" ] || { echo "$folder already exists" >&2; exit 1; }
[ -z "$(ss -tlnH "sport = :$port")" ] || { echo "Port $port is in use" >&2; exit 1; }
umask 077
mkdir -p "$folder" "$units"
cat > "$folder/keys"
[ -s "$folder/keys" ] || { echo "No keys on stdin" >&2; exit 1; }
cp "$(dirname "$0")/gate.py" "$folder/gate.py"
python3 -m venv "$folder/venv"
"$folder/venv/bin/pip" install -q websockets==15.0.1
cloudflared tunnel create --credentials-file "$folder/tunnel.json" "$name"
cloudflared tunnel route dns "$name" "$host"
cat > "$folder/tunnel.yml" <<Y
tunnel: $name
credentials-file: $folder/tunnel.json
ingress:
  - hostname: $host
    service: http://127.0.0.1:$port
  - service: http_status:404
Y
cat > "$units/$name-gate.service" <<Y
[Unit]
Description=Keys for the private speech service $host
After=network.target

[Service]
ExecStart=%h/.config/$name/venv/bin/python %h/.config/$name/gate.py $port $service %h/.config/$name/keys
Restart=always
RestartSec=3
MemoryMax=512M
CPUQuota=100%

[Install]
WantedBy=default.target
Y
cat > "$units/$name-tunnel.service" <<Y
[Unit]
Description=Cloudflare Tunnel for $host
After=$name-gate.service network.target
Requires=$name-gate.service

[Service]
ExecStart=$(command -v cloudflared) tunnel --config %h/.config/$name/tunnel.yml --no-autoupdate run $name
Restart=always
RestartSec=5
MemoryMax=512M

[Install]
WantedBy=default.target
Y
systemctl --user daemon-reload
systemctl --user enable --now "$name-gate.service" "$name-tunnel.service"
