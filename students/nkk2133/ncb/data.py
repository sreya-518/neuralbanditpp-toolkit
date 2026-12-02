import numpy as np
import pandas as pd

def load_data(file_path = "data/covtype.data.gz", n_bins = 5):
    """
    Load data from a CSV file into a pandas DataFrame.
    """
    df = pd.read_csv(file_path, header=None)
    X = df.iloc[:, :-1].to_numpy()
    y = df.iloc[:, -1].to_numpy() - 1

    new_cols = []
    for j in range(10):
        col = X[:, j]
        bin_edges = np.quantile(col, np.linspace(0, 1, n_bins + 1))[1:-1]
        binned_col = np.searchsorted(bin_edges, col) + j*n_bins
        new_cols.append(binned_col)

    binned_wilderness = X[:, 10:14].argmax(axis=1) + 10*n_bins
    binned_soil = X[:, 14:54].argmax(axis=1) + 10*n_bins + 4
    new_cols.append(binned_wilderness)
    new_cols.append(binned_soil)

    return np.stack(new_cols, axis=1), y

if __name__ == "__main__":
    idx, y = load_data()
    print("shape:", idx.shape, "max index:", idx.max())
    np.savez_compressed("data/covtype_binned.npz", idx=idx, y=y)