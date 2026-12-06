"""NeuralBandit reproduction and NeuralBandit++ (NumPy, CPU).

Modules
  bandit        reproduction agents (Random, Banditron, LinUCB, CTS, NB1, NB2, NB3) and run()
  update_rules  NB1/NB2/NB3 under update rules B and C
  committee     scores every member of an ensemble in one pass
  ensemble      EnsembleBandit: NeuralBandit++ and the ensemble ablations
  ce_loss       NB1 trained with cross-entropy
  neural_ucb    Neural UCB and Neural TS (diagonal Z)
  scaled_init   NB1 with fan-in scaled initial weights
  agents        make_agent(name, seed): every agent in the paper by name
  runner        parallel job runner that saves per-step rewards
"""
