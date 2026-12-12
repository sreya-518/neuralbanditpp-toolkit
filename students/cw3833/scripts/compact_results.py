"""Write compact copies of result files (actions int8, rewards uint8, regrets float32; no diagnostics)."""
import sys
from pathlib import Path
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for suite in sorted(p for p in src.iterdir() if p.is_dir()):
    out = dst / suite.name; out.mkdir(parents=True, exist_ok=True)
    for f in suite.iterdir():
        if f.suffix == '.npz':
            with np.load(f) as z:
                keep = {k: z[k] for k in z.files if k not in ('actions', 'rewards', 'regrets', 'diagnostics', 'oracle')}
                np.savez_compressed(out / f.name, actions=z['actions'].astype(np.int8),
                                    rewards=z['rewards'].astype(np.uint8),
                                    regrets=z['regrets'].astype(np.float32), **keep)
        else:
            (out / f.name).write_bytes(f.read_bytes())
