"""Builds results/tool_bank.npz: the frozen tools' answers on the 200,000 stream rows of the Track 8 experiments
(strong random forest on raw features, kNN-5 and logistic regression on the binary features)."""
import numpy as np
from common import ROOT
from neuralbandit_pp.data import load_stream
from neuralbandit_pp.llm.tools import build_tool_bank

if __name__ == "__main__":
    idx, y, D, X = load_stream("paper")
    bank = build_tool_bank(idx, y, D, X)
    for n in ("strong_rf", "knn5", "logreg"):
        print(n, "accuracy on the stream rows:", round(float(np.mean(bank[n] == y[bank["pool"]])), 4))
    np.savez_compressed(ROOT / "results" / "tool_bank.npz", **bank)
