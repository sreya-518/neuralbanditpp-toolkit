#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source env.sh
python evaluation/run_game.py --algo nb2,nb2_reset,nb2_cpm,nb2_cpm_F1 --steps 300000 --drift_every 25000 --runs 3
python evaluation/stats.py --kind game --steps 300000 --drift_every 25000 --base nb2 --algos nb2_reset,nb2_cpm,nb2_cpm_F1
python visualizations/plots_game.py --steps 300000 --drift_every 25000