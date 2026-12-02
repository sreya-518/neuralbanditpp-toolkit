"""Short, stable file names for result files (Windows paths max out at 260
characters, so names stay compact)."""

ALGO_ID = {
    "NB1": "nb1", "NB2": "nb2", "NB3": "nb3", "NB++": "nbpp",
    "NB++ w/o TS": "nbpp-ts", "NB++ w/o replay": "nbpp-rep", "NB++ w/o discount": "nbpp-disc",
    "NB++ w/o bootstrap": "nbpp-boot", "NB++ w/o optimism": "nbpp-opt", "NB++ lean": "nbpp-lean", "NB3 w/o IPW": "nb3-ipw",
    "LinUCB": "linucb", "LinTS": "lints", "NeuralTS": "nts", "Banditron": "bandi",
    "Random": "rand", "kNN router": "knn", "kNN router (price-aware)": "knn-pa",
    "Always GPT-4": "gpt4",
}
SCEN_ID = {"stationary": "st", "new_model": "nm", "price_cut": "pc", "task_shift": "ts"}


def routing_file(scen, lam, algo, rep, seed):
    return f"{SCEN_ID[scen]}_{lam}_{ALGO_ID[algo]}_{rep}_s{seed}.npz"


def routing_glob(scen, lam, algo, rep):
    return f"{SCEN_ID[scen]}_{lam}_{ALGO_ID[algo]}_{rep}_s*.npz"
