#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 CAPTURE_DIR" >&2
    exit 2
fi
capture=$(cd "$1" && pwd)
adapter=$(cd "$(dirname "$0")" && pwd)
rosrun feature_tracker feature_tracker _config_file:="$capture/config.yaml" > "$capture/tracker.log" 2>&1 &
tracker=$!
rosrun vins_estimator vins_estimator _config_file:="$capture/config.yaml" > "$capture/estimator.log" 2>&1 &
estimator=$!
trap 'kill "$tracker" "$estimator" 2>/dev/null || true' EXIT
"${ROS_PYTHON:-python}" "$adapter/replay.py" --output "$capture"
