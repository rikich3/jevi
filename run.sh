#!/bin/bash
# Jebi Hackathon 2026 - Entrypoint
#
# Inputs disponibles en ./inputs/:
#   - shovel_left.mp4  (o left.mp4)
#   - shovel_right.mp4 (o right.mp4)
#   - imu_data.csv     (o imu/imu_data.csv)
#
# Outputs escritos en ./outputs/

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo " Jebi Hackathon 2026 – EX-5600 Analyser"
echo "========================================"
echo "Inputs:"
ls -la inputs/

mkdir -p outputs

echo ""
echo "Ejecutando dashboard de productividad IMU + Cámara..."
python -m solution.dashboard --inputs inputs

echo ""
echo "Outputs generados:"
ls -la outputs/
echo "Done."
