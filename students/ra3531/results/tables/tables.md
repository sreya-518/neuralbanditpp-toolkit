## Main table (held-out accuracy %, cumulative reward in millions, adaptation steps)

| method | seeds | held-out (stat) | held-out (drift) | cum. reward stat | cum. reward drift | adaptation steps | µs/step | parameters |
|---|---|---|---|---|---|---|---|---|
| NB1_paper | 10 | 78.5 ± 0.4 | 73.6 ± 0.6 | 1.735 ± 0.003 | 1.626 ± 0.005 | 28235 ± 4794 | 3.5 ± 0.2 | 16,625 |
| NB2 | 10 | 75.9 ± 2.7 | 72.2 ± 1.7 | 1.650 ± 0.042 | 1.542 ± 0.029 | 28283 ± 7812 | 4.4 ± 3.5 | 361,095 |
| NB3 | 10 | 71.0 ± 0.7 | 62.7 ± 12.6 | 1.589 ± 0.006 | 1.472 ± 0.026 | 50023 ± 8412 | 19.4 ± 0.7 | 361,095 |
| LinUCB | 10 | 72.0 ± 0.0 | 38.4 ± 0.0 | 1.651 ± 0.000 | 0.940 ± 0.000 | 200000 ± 0 | 35.1 ± 5.8 | 62,510 |
| L0_NB1 | 10 | 79.1 ± 0.5 | 73.6 ± 0.6 | 1.732 ± 0.005 | 1.618 ± 0.006 | 22953 ± 2420 | 11.7 ± 0.3 | 66,500 |
| L1_+encoding | 5 | 83.9 ± 0.4 | 75.3 ± 1.0 | 1.816 ± 0.004 | 1.664 ± 0.004 | 32222 ± 2877 | 40.7 ± 1.0 | 556,500 |
| L2_+cap | 5 | 85.4 ± 0.1 | 71.0 ± 2.4 | 1.852 ± 0.003 | 1.612 ± 0.003 | 62607 ± 4832 | 41.3 ± 1.1 | 556,500 |
| L3_+latent_map | 5 | 84.8 ± 0.3 | 82.2 ± 3.5 | 1.812 ± 0.010 | 1.775 ± 0.036 | 10735 ± 5890 | 42.2 ± 1.7 | 556,500 |
| L4_+shared_trunk_no_map | 10 | 91.7 ± 0.1 | 62.1 ± 7.5 | 2.078 ± 0.001 | 1.652 ± 0.030 | 164162 ± 28167 | 51.7 ± 4.1 | 641,705 |
| NBPP_final | 10 | 91.7 ± 0.1 | 91.4 ± 0.3 | 2.057 ± 0.001 | 2.042 ± 0.003 | 4348 ± 370 | 51.2 ± 1.1 | 641,705 |
| A_no_encoding | 3 | 85.9 ± 0.1 | 85.6 ± 0.3 | 1.902 ± 0.000 | 1.888 ± 0.004 | 3574 ± 560 | 20.2 ± 0.2 | 81,705 |
| A_no_compl_loss | 3 | 48.7 ± 0.0 | 48.7 ± 0.0 | 1.068 ± 0.000 | 1.067 ± 0.000 | 2018 ± 25 | 50.5 ± 0.4 | 641,705 |
| A_no_cap | 3 | 67.4 ± 16.5 | 58.5 ± 16.9 | 1.394 ± 0.200 | 1.499 ± 0.115 | 2893 ± 627 | 50.0 ± 0.2 | 641,705 |
| A_no_label_smoothing | 3 | 91.4 ± 0.1 | 91.3 ± 0.1 | 2.056 ± 0.001 | 2.037 ± 0.000 | 4840 ± 330 | 52.6 ± 2.2 | 641,705 |
| A_no_lr_decay | 3 | 91.5 ± 0.1 | 90.8 ± 0.4 | 2.033 ± 0.002 | 2.013 ± 0.005 | 4093 ± 353 | 51.7 ± 2.0 | 641,705 |
| A_no_explore_schedule | 3 | 91.7 ± 0.1 | 91.5 ± 0.2 | 2.058 ± 0.001 | 2.043 ± 0.005 | 5323 ± 577 | 51.8 ± 1.1 | 641,705 |

Adaptation steps = steps after each drift until the 2k-step rolling accuracy is back to 90% of its own pre-drift level (200000 = never). Not meaningful for the two ablations that collapse (no complementary loss, no cap): they recover quickly to an already very low level.

Feature drift (not a relabelling - limit of the latent map):
- L4_+shared_trunk_no_map: held-out 80.7 ± 0.1, cum. reward 1.829M
- NBPP_final: held-out 80.5 ± 0.1, cum. reward 1.799M

## Track 8, simulated tools (cumulative net reward in thousands)

| config | stat | env | tool | both | strong-tool use after rename |
|---|---|---|---|---|---|
| no_map | 876.3 ± 0.5 | 785.8 ± 2.4 | 834.0 ± 0.5 | 812.7 ± 1.5 | 0.01 |
| shared_thompson | 866.2 ± 0.4 | 831.2 ± 28.2 | 822.1 ± 0.6 | 800.4 ± 9.2 | 0.01 |
| shared_ucb | 876.3 ± 0.5 | 792.2 ± 2.9 | 834.0 ± 0.5 | 809.6 ± 6.2 | 0.01 |
| hybrid_ucb | 876.3 ± 0.5 | 797.5 ± 5.5 | 834.0 ± 0.5 | 814.2 ± 1.9 | 0.01 |
| pertool_ucb_reprobe | 876.3 ± 0.5 | 861.6 ± 7.8 | 876.2 ± 0.5 | 860.3 ± 7.7 | 0.59 |
| agreement | 876.3 ± 0.5 | 831.2 ± 5.2 | 874.1 ± 2.5 | 834.1 ± 4.9 | 0.42 |
| FINAL | 876.3 ± 0.5 | 869.1 ± 5.1 | 875.0 ± 1.0 | 864.8 ± 4.6 | 0.68 |

## Track 8, real LLM tool (50k fresh plots; cumulative net reward in thousands)

| RAG | cost | replay | config | change | no change | first 5k (change) | acc. last 10k (change) | LLM use after change |
|---|---|---|---|---|---|---|---|---|
| rag | 0.05 | 0 | llm_only_FINALmaps | 37.84 ± 0.01 | 37.76 ± 0.01 | 3830 | 0.804 | 1.00 |
| rag | 0.05 | 0 | llm_only_naive | 18.56 ± 0.01 | 37.76 ± 0.01 | 3830 | 0.034 | 1.00 |
| rag | 0.05 | 0 | own_only | 35.77 ± 0.09 | 35.77 ± 0.09 | 3259 | 0.732 | 0.00 |
| rag | 0.05 | 0 | router_FINAL | 37.12 ± 0.15 | 37.35 ± 0.14 | 3711 | 0.782 | 0.50 |
| rag | 0.05 | 0 | router_no_map | 36.90 ± 0.13 | 37.35 ± 0.14 | 3711 | 0.739 | 0.01 |
| rag | 0.05 | 0 | router_shared_thompson | 36.14 ± 0.13 | 36.62 ± 0.17 | 3642 | 0.723 | 0.00 |
| rag2 | 0.02 | 0 | router_FINAL | 40.64 ± 0.63 | 41.60 ± 0.29 | 3854 | 0.847 | 0.75 |
| rag2 | 0.02 | 0 | router_no_map | 38.83 ± 0.29 | 41.60 ± 0.29 | 3854 | 0.739 | 0.01 |
| rag2 | 0.05 | 0 | llm_only_FINALmaps | 40.64 ± 0.01 | 40.72 ± 0.01 | 4074 | 0.861 | 1.00 |
| rag2 | 0.05 | 0 | llm_only_naive | 19.77 ± 0.01 | 40.72 ± 0.01 | 4074 | 0.026 | 1.00 |
| rag2 | 0.05 | 0 | own_only | 35.77 ± 0.09 | 35.77 ± 0.09 | 3259 | 0.732 | 0.00 |
| rag2 | 0.05 | 0 | router_FINAL | 39.34 ± 0.21 | 40.06 ± 0.19 | 3735 | 0.849 | 0.74 |
| rag2 | 0.05 | 0 | router_no_map | 38.04 ± 0.19 | 40.06 ± 0.19 | 3735 | 0.739 | 0.01 |
| rag2 | 0.05 | 0 | router_shared_thompson | 37.37 ± 0.21 | 39.47 ± 0.19 | 3673 | 0.722 | 0.00 |
| rag2 | 0.05 | 4 | llm_only_FINALmaps | 40.64 ± 0.01 | 40.72 ± 0.01 | 4074 | 0.861 | 1.00 |
| rag2 | 0.05 | 4 | llm_only_naive | 19.77 ± 0.01 | 40.72 ± 0.01 | 4074 | 0.026 | 1.00 |
| rag2 | 0.05 | 4 | own_only | 36.75 ± 0.11 | 36.75 ± 0.11 | 3300 | 0.763 | 0.00 |
| rag2 | 0.05 | 4 | router_FINAL | 39.44 ± 0.28 | 40.04 ± 0.20 | 3739 | 0.848 | 0.63 |
| rag2 | 0.05 | 4 | router_no_map | 38.66 ± 0.30 | 40.04 ± 0.20 | 3739 | 0.768 | 0.00 |
| rag2 | 0.05 | 4 | router_shared_thompson | 37.90 ± 0.37 | 39.45 ± 0.21 | 3670 | 0.749 | 0.01 |
| rag2 | 0.1 | 0 | router_FINAL | 37.55 ± 0.16 | 37.91 ± 0.14 | 3706 | 0.837 | 0.56 |
| rag2 | 0.1 | 0 | router_no_map | 37.02 ± 0.16 | 37.91 ± 0.14 | 3706 | 0.738 | 0.01 |

## Second data set: EV battery-pack fault diagnosis (CH-BatteryGen, 1,000 vehicles, 4 classes; held-out = 200 unseen vehicles)

Held-out accuracy (%) and macro-F1 (x100) over the 4 classes (80% of segments are 'normal'). drift = labels rotate every 125k steps; chem = 250k steps on LFP packs, then 250k on NCM packs.

| method | acc. stat | F1 stat | acc. drift | F1 drift | acc. chem (NCM / LFP) | steps to recover: drift | chem |
|---|---|---|---|---|---|---|---|
| NB1_paper (n=5) | 90.4 ± 0.5 | 76.2 ± 1.8 | 87.7 ± 1.2 | 63.9 ± 6.1 | 88.7 / 80.5 | 2,408 | 5,168 |
| NB2 (n=5) | 88.7 ± 1.5 | 68.5 ± 6.9 | 86.0 ± 2.8 | 54.6 ± 14.7 | 87.7 / 81.4 | 11,731 | 7,239 |
| NB3 (n=5) | 89.5 ± 0.3 | 73.2 ± 0.7 | 87.9 ± 1.8 | 65.1 ± 9.1 | 87.1 / 81.4 | 4,959 | 3,934 |
| LinUCB (n=5) | 89.4 ± 0.0 | 71.8 ± 0.0 | 86.6 ± 0.0 | 59.3 ± 0.0 | 85.7 / 85.3 | 78,336 | 6,347 |
| NBPP_paper_encoding (n=5) | 91.1 ± 0.3 | 80.7 ± 0.5 | 90.8 ± 0.2 | 79.5 ± 0.4 | 90.2 / 82.4 | 5,680 | 13,113 |
| NBPP_no_map (n=5) | 91.6 ± 0.3 | 80.7 ± 0.7 | 91.9 ± 0.3 | 81.2 ± 0.8 | 91.2 / 84.1 | 6,357 | 9,107 |
| NBPP_final (n=5) | 91.8 ± 0.2 | 80.8 ± 0.4 | 92.0 ± 0.3 | 81.3 ± 0.9 | 91.0 / 83.5 | 6,742 | 9,228 |

Reference (full labels, same features): random forest 92.4% (macro-F1 81.6); trained on LFP only and tested on NCM: 81.1% (macro-F1 30.3); always 'normal': 80.0%.

## Track 8 with real LLMs at scale: routing on saved answers (routellm)

Net reward per prompt = correct - price (most expensive model costs LAMBDA). Online router: mean ± std over seeds; 'after' = from the silent downgrade of the strongest model (middle of the stream) on.

| LAMBDA | scenario | online router | ...after downgrade | best fixed model | offline router (full labels, frozen) | ...after downgrade | random | oracle |
|---|---|---|---|---|---|---|---|---|
| 0.1 | stat | 0.706 ± 0.002 (n=10) | - | 0.707 | 0.706 | - | 0.693 | 0.840 |
| 0.1 | downgrade | 0.684 ± 0.002 (n=10) | 0.675 ± 0.002 | 0.679 | 0.662 | 0.636 | 0.663 | 0.761 |
| 0.3 | stat | 0.669 ± 0.002 (n=10) | - | 0.673 | 0.640 | - | 0.590 | 0.799 |
| 0.3 | downgrade | 0.667 ± 0.001 (n=10) | 0.672 ± 0.001 | 0.673 | 0.615 | 0.603 | 0.560 | 0.737 |
