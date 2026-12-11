import unittest
import numpy as np
from prepare_holdout import prepare,split_indices
from model import shared_run,shared_train,predict,probabilities
from independent_cap import neural_run,neural_train,forward
from holdout import frozen_shared,frozen_independent


class HoldoutTests(unittest.TestCase):
    def test_no_test_feature_leakage(self):
        raw=np.zeros((70,55));raw[:,:10]=np.arange(70)[:,None]
        raw[:,-1]=np.tile(np.arange(1,8),10)
        train,test=split_indices(raw[:,-1],seed=2026,test_fraction=.2)
        self.assertEqual(len(set(train)&set(test)),0)
        self.assertEqual(len(train)+len(test),len(raw))
        a=prepare(raw);modified=raw.copy();modified[test,:10]+=100000
        b=prepare(modified)
        np.testing.assert_array_equal(a[4],b[4]);np.testing.assert_array_equal(a[5],b[5])
        np.testing.assert_array_equal(a[6],b[6]);np.testing.assert_array_equal(a[0],b[0])

    def test_checkpoint_and_frozen_policy(self):
        rng=np.random.default_rng(4);x=rng.integers(0,2,(15,4),dtype=np.uint8)
        y=rng.integers(0,7,15);order=np.arange(15)
        sizes=np.array([1,3]);rates=np.array([.01,.1])
        args=(x,y,order,0,200,sizes,rates,2,13,.005,.1,50,100.)
        for kind,train,run,evaluate in ((0,shared_train,shared_run,frozen_shared),
                                         (1,neural_train,neural_run,frozen_independent)):
            rewards,logw,counts,w1,w2=train(*args)
            prior=run(*args)
            for a,b in zip((rewards,logw,counts),prior):np.testing.assert_array_equal(a,b)
            before1=w1.copy();before2=w2.copy();beforelog=logw.copy()
            selector=logw if kind==0 else logw[0]
            actual=evaluate(x,y,sizes,selector,w1,w2,.005,.1,3)
            probs=probabilities(selector,.1)
            expected=[]
            for i in range(len(y)):
                score=.005/7
                for j in range(len(sizes)):
                    if kind==0:pred=predict(x[i],w1[j],w2[j],sizes[j])[1]
                    else:pred=forward(x[i],w1,w2,sizes)[0][j]
                    score+=(1-.005)*probs[j]*(np.argmax(pred)==(int(y[i])+3)%7)
                expected.append(score)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-15)
            np.testing.assert_array_equal(w1,before1);np.testing.assert_array_equal(w2,before2)
            np.testing.assert_array_equal(logw,beforelog)


if __name__=='__main__':unittest.main()
