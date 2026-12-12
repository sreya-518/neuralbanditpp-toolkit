"""Exogenous, paired streams; no policy may access labels/counterfactual means."""
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
import numpy as np


def synthetic(seed, horizon, kind, d=8, k=4):
    """Nonlinear Bernoulli rewards with a known dynamic conditional-mean oracle."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (horizon, d))
    theta = rng.normal(size=(d, k))
    phases = np.arange(k) * np.pi / 2
    z = x @ theta / np.sqrt(d) + 1.5 * np.sin(2.5*x[:, :1] + phases) * x[:, 1:2]
    mu0 = 0.1 + 0.8 / (1.0 + np.exp(-2.0*z))
    mu1 = np.roll(mu0, 1, axis=1)
    if kind == 'stationary':
        mix = np.zeros(horizon)
    elif kind == 'abrupt':
        mix = (np.arange(horizon) >= horizon // 2).astype(float)
    elif kind == 'gradual':
        mix = np.clip((np.arange(horizon)-horizon/3)/(horizon/3), 0.0, 1.0)
    else:
        raise ValueError(kind)
    mu = mu0*(1-mix[:, None]) + mu1*mix[:, None]
    rewards = (rng.random((horizon, k)) < mu).astype(float)
    return np.column_stack([x, np.ones(horizon)]), rewards, mu


def prepare_covertype(directory='data'):
    p = Path(directory);p.mkdir(exist_ok=True, parents=True)
    cached = p/'covertype94.npz'
    if cached.exists():
        return cached
    gz = p/'covtype.data.gz'
    if not gz.exists():
        zip_path=p/'covertype_download.zip'
        urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/31/covertype.zip', zip_path)
        with zipfile.ZipFile(zip_path) as z:
            gz.write_bytes(z.read('covtype.data.gz'))
        zip_path.unlink()
    with gzip.open(gz, 'rt') as stream:
        raw = np.loadtxt(stream, delimiter=',', dtype=np.int32)
    assert raw.shape == (581012, 55)
    X = np.zeros((len(raw), 94), dtype=np.uint8)
    edges = np.quantile(raw[:, :10], [.2, .4, .6, .8], axis=0)
    for j in range(10):
        bins = np.searchsorted(edges[:, j], raw[:, j], side='right')
        X[np.arange(len(raw)), 5*j+bins] = 1
    X[:, 50:] = raw[:, 10:54]
    y = raw[:, -1] - 1
    np.savez_compressed(cached, X=X, y=y, edges=edges)
    (p/'provenance.json').write_text(json.dumps({
        'source':'https://archive.ics.uci.edu/dataset/31/covertype',
        'raw_gzip_sha256':hashlib.sha256(gz.read_bytes()).hexdigest(),
        'shape':list(raw.shape),'encoding':'10 features x 5 quantile bins + 44 binary features',
        'quantiles':'Full-feature, label-free transductive fit; same as reproduction convention.',
        'ties':'right bin; duplicate edges retained to preserve 94 dimensions'
    },indent=2))
    return cached


def covertype(seed, horizon, kind, directory='data', drift_interval=500000):
    with np.load(prepare_covertype(directory)) as data:
        X, y = data['X'], data['y']
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    offset = rng.integers(len(y))
    idx = order[(np.arange(horizon)+offset) % len(y)]
    labels = y[idx].copy()
    if kind == 'abrupt':
        labels = (labels + np.arange(horizon)//drift_interval) % 7
    elif kind != 'stationary':
        raise ValueError(kind)
    rewards = np.eye(7)[labels]
    return X[idx].astype(np.float64), rewards, rewards.copy()
