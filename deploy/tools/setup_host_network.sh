#!/usr/bin/env bash
set -euo pipefail

# Raise Linux UDP receive/send buffer limits for Unitree G1 CycloneDDS traffic.
# Must be run interactively with sudo:
#   sudo bash deploy/tools/setup_host_network.sh

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    echo "Please run as root: sudo bash $0" >&2
    exit 1
fi

CONF="/etc/sysctl.d/99-g1-dds.conf"
cat > "$CONF" <<'EOF'
# Unitree G1 CycloneDDS UDP buffer tuning
net.core.rmem_max=16777216
net.core.wmem_max=16777216
net.core.rmem_default=2097152
net.core.wmem_default=2097152
EOF

sysctl -p "$CONF"

RMEM="$(cat /proc/sys/net/core/rmem_max)"
WMEM="$(cat /proc/sys/net/core/wmem_max)"
echo "Verified: rmem_max=${RMEM}, wmem_max=${WMEM}"
if (( RMEM < 8388608 )); then
    echo "ERROR: net.core.rmem_max (${RMEM}) is still below 8388608!" >&2
    exit 1
fi
echo "OK: Host UDP buffers configured persistently in ${CONF}"
