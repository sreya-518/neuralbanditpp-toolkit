import sys
from pathlib import Path
import unittest
import numpy as np
from independent_cap import neural_run, forward, update_networks


class IndependentCapTests(unittest.TestCase):
    def test_uncapped_matches_reproduction(self):
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'reproduce'))
        import bandits as original
        rng=np.random.default_rng(9)
        x=rng.integers(0,2,(19,6),dtype=np.uint8);y=rng.integers(0,7,19);order=np.arange(19)
        for variant in (1,2,3):
            sizes=np.array([2]) if variant==1 else np.array([2,3])
            rates=np.array([.1]) if variant==1 else np.array([.1,.01])
            args=(x,y,order,0,500,sizes,rates,variant,42,.005,.1,120)
            actual=neural_run(*args,0.0);expected=original.neural_run(*args)
            for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)

    def test_cap_limits_only_played_predictor_update(self):
        x=np.array([1.,1.]);w1=np.full((1,2,1,2),.2);w2=np.full((1,2,1),.3)
        sizes=np.array([1]);rates=np.array([.01]);scores,hidden=forward(x,w1,w2,sizes)
        a=w1.copy();b=w2.copy();c=w1.copy();d=w2.copy()
        update_networks(x,0,1.,.001,scores,hidden,a,b,sizes,rates,0.)
        update_networks(x,0,1.,.001,scores,hidden,c,d,sizes,rates,10.)
        np.testing.assert_allclose((c-w1)*100,a-w1,atol=1e-12)
        np.testing.assert_allclose((d-w2)*100,b-w2,atol=1e-12)
        np.testing.assert_array_equal(c[:,1],w1[:,1]);np.testing.assert_array_equal(d[:,1],w2[:,1])


if __name__=='__main__':unittest.main()
