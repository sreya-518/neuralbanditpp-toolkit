#!/bin/bash
# Every run used in the paper. Runs are independent; N_PARALLEL of them run at the same time.
# Each run writes results/runs/<group>/<name>.json; then: python aggregate.py && python make_figures.py
set -e
cd "$(dirname "$0")"
N_PARALLEL=${N_PARALLEL:-2}
jobs=$(mktemp)
# EV battery data: download (369 MB), unpack (8.7 GB) and compute the segment features once, before the parallel runs
python -c "import sys; sys.path.insert(0, '..'); from neuralbandit_pp.ev_battery import build_features; build_features()"

# --- main table and ladder: 10 seeds for the main methods, 5 for intermediate ladder steps, 3 for ablations
for s in $(seq 0 9); do for st in stat drift; do for c in NBPP_final L0_NB1 NB1_paper NB2 NB3 LinUCB L4_+shared_trunk_no_map; do
  echo "python run_main.py $c $st $s" >> $jobs; done; done; done
for s in 0 1 2 3 4; do for st in stat drift; do for c in L1_+encoding L2_+cap L3_+latent_map; do
  echo "python run_main.py $c $st $s" >> $jobs; done; done; done
for s in 0 1 2; do
  for st in stat drift; do for c in A_no_encoding A_no_compl_loss A_no_cap A_no_label_smoothing A_no_lr_decay A_no_explore_schedule; do
    echo "python run_main.py $c $st $s" >> $jobs; done; done
  echo "python run_main.py NBPP_final featuredrift $s" >> $jobs
  echo "python run_main.py L4_+shared_trunk_no_map featuredrift $s" >> $jobs
done

# --- Track 8 with simulated tools: 4 scenarios x 7 configurations x 10 seeds
for s in $(seq 0 9); do for sc in stat env tool both; do
  for c in no_map shared_thompson shared_ucb hybrid_ucb pertool_ucb_reprobe FINAL agreement; do
    echo "python run_track8.py $sc $c $s" >> $jobs; done; done; done

# --- Track 8 with the real LLM tool (cached Claude answers): 10 seeds
for s in $(seq 0 9); do for sc in change nochange; do
  for c in own_only llm_only_naive llm_only_FINALmaps router_no_map router_shared_thompson router_FINAL; do
    for r in 0 4; do echo "python run_llm_agent.py $c $s $sc rag2 0.05 $r" >> $jobs; done
    echo "python run_llm_agent.py $c $s $sc rag 0.05 0" >> $jobs
  done
  for c in router_no_map router_FINAL; do for cost in 0.02 0.1; do
    echo "python run_llm_agent.py $c $s $sc rag2 $cost 0" >> $jobs; done; done
done; done

# --- second data set: EV battery-pack fault diagnosis (CH-BatteryGen, 1,000 vehicles), 5 seeds
for s in $(seq 0 4); do for st in stat drift chem; do
  for c in NBPP_final NBPP_no_map NBPP_paper_encoding LinUCB NB1_paper NB3 NB2; do
    echo "python run_ev.py $c $st $s" >> $jobs; done; done; done

# --- Track 8 with real LLMs at scale: routing on saved answers (RouteLLM MMLU: GPT-4 vs Mixtral; RouterBench: 11 LLMs)
SOURCES="routellm"; [ -f ../data/routerbench/routerbench_0shot.pkl ] && SOURCES="routellm routerbench"
for src in $SOURCES; do for l in 0.1 0.3; do for sc in stat downgrade; do
  echo "python run_routing.py $src $sc baselines $l 0" >> $jobs
  for s in $(seq 0 9); do echo "python run_routing.py $src $sc router $l $s" >> $jobs; done
done; done; done

echo "$(wc -l < $jobs) runs"
cat $jobs | xargs -P $N_PARALLEL -I{} sh -c "{}"
rm $jobs
python ev_reference.py
