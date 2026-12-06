import pandas as pd
from ucimlrepo import fetch_ucirepo 
from sklearn.utils import shuffle
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)

covertype = fetch_ucirepo(id=31) 
df = pd.concat([covertype.data.features , covertype.data.targets ], axis=1)
cols_to_bin = [
    'Elevation', 'Aspect', 'Slope', 
    'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology', 
    'Horizontal_Distance_To_Roadways', 'Hillshade_9am', 
    'Hillshade_Noon', 'Hillshade_3pm', 'Horizontal_Distance_To_Fire_Points'
]
bin_edges = {}
df2 = df.copy()  

for col in cols_to_bin:
    labels = [f'{col}_Q{i}' for i in range(1, 6)]
    binned, edges = pd.qcut(df[col], q=5, labels=labels,
                            retbins=True, duplicates='drop')
    bin_edges[col] = edges
    dummies = pd.get_dummies(binned, dtype='uint8')
    print(binned.value_counts(normalize=True))

    df2 = pd.concat([df2, dummies], axis=1).drop(columns=[col])

X = df2.drop(columns=['Cover_Type'])
y = df2['Cover_Type']-1
assert X.shape == (581012, 94)
assert (X.sum(axis=1) == 12).all()

X, y = shuffle(X, y, random_state=42)

X = X.reset_index(drop=True)
y = y.reset_index(drop=True)
X_arr = X.to_numpy().astype('uint8')
y_arr = y.to_numpy().astype('int64')
np.save(DATA / 'X.npy', X_arr)
np.save(DATA / 'y.npy', y_arr)
with open(DATA / 'columns.json', 'w') as f:
    json.dump(list(X.columns), f)

with open(DATA / 'bin_edges.json', 'w') as f:
    json.dump({col: edges.tolist() for col, edges in bin_edges.items()}, f, indent=2)