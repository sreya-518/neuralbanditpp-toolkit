"""Create one fixed stratified split and fit quantile bins on training data only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np

URL='https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz'
SHA='614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771'


def split_indices(labels,seed=2026,test_fraction=.2):
    # Split within each class so both sets preserve the class distribution.
    rng=np.random.default_rng(seed);train=[];test=[]
    for label in np.unique(labels):
        indices=rng.permutation(np.flatnonzero(labels==label))
        count=int(round(len(indices)*test_fraction))
        test.append(indices[:count]);train.append(indices[count:])
    return rng.permutation(np.concatenate(train)),rng.permutation(np.concatenate(test))


def transform(raw,edges):
    # Convert ten continuous features into five bins each and retain 44 indicators.
    result=np.zeros((len(raw),94),dtype=np.uint8)
    for j in range(10):
        bins=np.searchsorted(edges[:,j],raw[:,j],side='right')
        result[np.arange(len(raw)),5*j+bins]=1
    result[:,50:]=raw[:,10:54].astype(np.uint8)
    return result


def prepare(raw,seed=2026,test_fraction=.2):
    labels=raw[:,54].astype(np.int64)-1
    train_idx,test_idx=split_indices(labels,seed,test_fraction)
    # Fit bin boundaries only on training rows to avoid using test-set features.
    edges=np.quantile(raw[train_idx,:10],[.2,.4,.6,.8],axis=0)
    return (transform(raw[train_idx],edges),labels[train_idx],
            transform(raw[test_idx],edges),labels[test_idx],train_idx,test_idx,edges)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='data/covtype.data.gz')
    p.add_argument('--output',default='data/holdout.npz')
    p.add_argument('--split-seed',type=int,default=2026)
    p.add_argument('--test-fraction',type=float,default=.2)
    a=p.parse_args()
    if not 0<a.test_fraction<1:p.error('test fraction must be between zero and one')
    source=Path(a.source);source.parent.mkdir(parents=True,exist_ok=True)
    if not source.exists():
        print('Downloading UCI Covertype...',flush=True);urllib.request.urlretrieve(URL,source)
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    if sha!=SHA:raise ValueError('Source checksum does not match verified UCI archive')
    with gzip.open(source,'rt') as f:raw=np.loadtxt(f,delimiter=',',dtype=np.float64)
    if raw.shape!=(581012,55):raise ValueError(f'Unexpected shape: {raw.shape}')
    x_train,y_train,x_test,y_test,train_idx,test_idx,edges=prepare(raw,a.split_seed,a.test_fraction)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    metadata={'source':URL,'source_sha256':sha,'split_seed':a.split_seed,'test_fraction':a.test_fraction,
              'train_examples':len(y_train),'test_examples':len(y_test),
              'bins':'training-only quintiles; ties assigned to upper bin', 'stratified_by_class':True}
    np.savez_compressed(out,x_train=x_train,y_train=y_train,x_test=x_test,y_test=y_test,
                        train_idx=train_idx,test_idx=test_idx,edges=edges,metadata=json.dumps(metadata,sort_keys=True))
    print(f'Saved {out}: {len(y_train):,} training and {len(y_test):,} test locations')


if __name__=='__main__':main()
