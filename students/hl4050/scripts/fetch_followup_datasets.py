"""Fetch the two version-1 OpenML data sets with the study loader and verify source bytes."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ncb.data import DATA_DIR, load_openml


def main():
    provenance = {}
    for name, data_id, expected_shape in [("letter", 6, (20_000, 26)), ("pendigits", 32, (10_992, 10))]:
        ds = load_openml(name)
        if (ds.n, ds.n_arms) != expected_shape or ds.n_features != 17:
            raise ValueError(f"Unexpected dimensions for {name}")
        metadata_url = f"https://openml.org/api/v1/json/data/{data_id}"
        with urlopen(metadata_url, timeout=30) as response:
            metadata = json.load(response)["data_set_description"]
        assert (metadata["name"], metadata["version"]) == (name, "1")
        with urlopen(metadata["url"], timeout=30) as response:
            source = response.read()
            resolved_url = response.url
        assert hashlib.md5(source).hexdigest() == metadata["md5_checksum"]
        cache = DATA_DIR / f"openml_{name}.npz"
        X = ds.dense()
        np.testing.assert_allclose(X[:, :-1].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(X[:, :-1].std(axis=0), 1, atol=1e-12)
        assert np.all(X[:, -1] == 1)
        provenance[name] = dict(openml_id=data_id, version=1, rows=ds.n, arms=ds.n_arms, raw_features=16,
                                loader_features=ds.n_features, shuffle_seed=0, metadata_url=metadata_url,
                                data_url=metadata["url"], resolved_url=resolved_url,
                                arff_sha256=hashlib.sha256(source).hexdigest(), arff_md5=metadata["md5_checksum"],
                                cache=str(cache.relative_to(ROOT)), cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
        print(name, provenance[name]["arff_sha256"], flush=True)
    (ROOT / "logs/followup/openml_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
