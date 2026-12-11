import unittest
import numpy as np
from model import predict, selected_prediction, update, shared_run, parameter_count


class SharedTests(unittest.TestCase):
    def test_gradient_and_unselected_heads(self):
        rng=np.random.default_rng(17)
        x=np.array([1.,0.,1.]); trunk=rng.uniform(-.2,.2,(2,3))
        heads=rng.uniform(-.2,.2,(3,2))
        before_trunk=trunk.copy();before_heads=heads.copy()
        eps=1e-6
        for kind,idx in [('trunk',(0,0)),('head',(1,0))]:
            pt=trunk.copy(); mt=trunk.copy(); ph=heads.copy(); mh=heads.copy()
            if kind=='trunk':pt[idx]+=eps;mt[idx]-=eps
            else:ph[idx]+=eps;mh[idx]-=eps
            qp=predict(x,pt,ph,2)[1][1];qm=predict(x,mt,mh,2)[1][1]
            grad=((1-qp)**2-(1-qm)**2)/(4*eps)
            t=trunk.copy();h=heads.copy()
            update(x,1,1.,.2,t,h,2,.01)
            change=(t[idx]-before_trunk[idx]) if kind=='trunk' else (h[idx]-before_heads[idx])
            self.assertAlmostEqual(change,-.01/.2*grad,places=9)
        update(x,1,1.,.2,trunk,heads,2,.01)
        np.testing.assert_array_equal(heads[[0,2]],before_heads[[0,2]])
        self.assertFalse(np.array_equal(trunk,before_trunk))

    def test_stream_and_counts(self):
        x=np.ones((7,3),dtype=np.uint8);y=np.arange(7);order=np.arange(7)
        for variant,sizes,rates in [(1,np.array([2]),np.array([.1])),
                                    (2,np.array([1,2]),np.array([.1,.01]))]:
            args=(x,y,order,0,100,sizes,rates,variant,13,.005,.1,30)
            a=shared_run(*args);b=shared_run(*args)
            np.testing.assert_array_equal(a[0],b[0])
            self.assertEqual(int(a[2].sum()),100)
            self.assertTrue(np.all(np.isfinite(a[1])))
        self.assertEqual(parameter_count([25],94),2525)
        self.assertEqual(parameter_count([1,5,25,50,100]*3,94),54843)

    def test_weight_cap_limits_update(self):
        x=np.array([1.,1.]);t=np.array([[.2,.1]]);h=np.array([[.3],[.4]])
        uncapped=t.copy();heads1=h.copy();capped=t.copy();heads2=h.copy()
        update(x,0,1.,.001,uncapped,heads1,1,.01,0.)
        update(x,0,1.,.001,capped,heads2,1,.01,10.)
        np.testing.assert_allclose((capped-t)*100,uncapped-t,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose((heads2-h)*100,heads1-h,rtol=1e-10,atol=1e-10)

    def test_selected_prediction_matches_all_heads(self):
        rng=np.random.default_rng(71)
        row=np.array([1.,0.,1.,1.]);trunk=rng.uniform(-.5,.5,(5,4));heads=rng.uniform(-.5,.5,(7,5))
        hidden,scores=predict(row,trunk,heads,5)
        for action in range(7):
            selected_hidden,score=selected_prediction(row,trunk,heads,5,action)
            np.testing.assert_array_equal(selected_hidden,hidden)
            self.assertEqual(score,scores[action])


if __name__=='__main__': unittest.main()
