"""Verify packaged invariants and exactly reproduce one saved training run."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import hashlib,json,sys,platform,unittest
import numpy as np
import scipy,sklearn,matplotlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuralbandit.agents import NeuralBandit1
from neuralbandit.data import load_router_data
from neuralbandit.checkpoints import load_checkpoint
from neuralbandit.experiment import state_hash,train_one_pass


def main():
    root=Path(__file__).resolve().parents[1]
    suite=unittest.defaultTestLoader.discover(str(root/'tests'))
    with (root/'results/test_log.txt').open('w') as f:
        result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError('unit/protocol checks failed; inspect test_log.txt')
    config,data=load_router_data(root/'data');train=data['train']
    with np.load(root/'data/router_features.npz',allow_pickle=False) as f:X=f['X_train'].copy()
    cp=root/'checkpoints/NeuralBandit1_lambda0p25_seed0.npz'
    saved=load_checkpoint(cp);meta=json.loads(cp.with_suffix('.json').read_text())
    fresh=NeuralBandit1(71,4,seed=0,**meta['parameters'])
    train_one_pass(fresh,X,train['ids'],train['matches'],train['costs'],.25,config['cost_normalization_cap_from_training'],0)
    assert state_hash(saved)==state_hash(fresh),'fresh training did not match checkpoint'
    summary={'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
             'checkpoint_restore_and_full_one_pass_repeat_exact':True,'reference_checkpoint':cp.name,
             'reproduced_state_sha256':state_hash(fresh),'router_test_outcomes_in_stage2':False,
             'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                         'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__}}
    (root/'results/verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
