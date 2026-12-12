import unittest
import numpy as np
from src.core import forward, update, exp3_probs, run_neural
from src.environments import synthetic


class BanditTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.w=rng.uniform(-.5,.5,(2,3,4,2))
        self.v=rng.uniform(-.5,.5,(2,3,4))
        self.widths=np.array([2,4])
        self.x=np.array([.3,-.7])

    def test_backprop_matches_finite_difference(self):
        w,v=self.w.copy(),self.v.copy();a=1;r=.9
        h,p=forward(w,v,self.widths,self.x)
        update(w,v,self.widths,np.array([1.,1.]),self.x,a,r,1.,h,p,np.ones(2))
        for index in [(0,1,0,0),(1,1,3,1)]:
            plus,minus=self.w.copy(),self.w.copy();delta=1e-6
            plus[index]+=delta;minus[index]-=delta
            fp=forward(plus,self.v,self.widths,self.x)[1][index[0],a]
            fm=forward(minus,self.v,self.widths,self.x)[1][index[0],a]
            numeric=(.5*(fp-r)**2-.5*(fm-r)**2)/(2*delta)
            self.assertAlmostEqual(self.w[index]-w[index],numeric,places=8)
        index=(1,1,2);plus,minus=self.v.copy(),self.v.copy();delta=1e-6
        plus[index]+=delta;minus[index]-=delta
        fp=forward(self.w,plus,self.widths,self.x)[1][1,a]
        fm=forward(self.w,minus,self.widths,self.x)[1][1,a]
        self.assertAlmostEqual(self.v[index]-v[index],(.5*(fp-r)**2-.5*(fm-r)**2)/(2*delta),places=8)

    def test_only_observed_action_updated(self):
        w,v=self.w.copy(),self.v.copy();h,p=forward(w,v,self.widths,self.x)
        update(w,v,self.widths,np.array([.1,.1]),self.x,1,1.,.1,h,p,np.ones(2))
        np.testing.assert_array_equal(w[:,[0,2]],self.w[:,[0,2]])
        np.testing.assert_array_equal(v[:,[0,2]],self.v[:,[0,2]])
        self.assertGreater(np.linalg.norm(w[:,1]-self.w[:,1]),0)

    def test_ips_expectation_matches_full_information_gradient(self):
        probs=np.array([.8,.1,.1]);r=np.array([0.,1.,0.])
        h,p=forward(self.w,self.v,self.widths,self.x)
        expected=np.zeros_like(self.w);full=self.w.copy();fullv=self.v.copy()
        for a in range(3):
            w,v=self.w.copy(),self.v.copy()
            update(w,v,self.widths,np.array([.1,.1]),self.x,a,r[a],probs[a],h,p,np.ones(2))
            expected+=probs[a]*(w-self.w)
            update(full,fullv,self.widths,np.array([.1,.1]),self.x,a,r[a],1.,h,p,np.ones(2))
        np.testing.assert_allclose(expected,full-self.w,atol=1e-15)

    def test_exp3_numerical_stability_and_support(self):
        p=exp3_probs(np.array([0.,-1e8,1e8]),.1)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertTrue(np.all(p>=.1/3))

    def test_paired_environments_and_regret_identity(self):
        x,r,mu=synthetic(7,40,'stationary')
        x2,r2,mu2=synthetic(7,40,'abrupt')
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(mu[:20],mu2[:20])
        np.testing.assert_allclose(mu2[20:],np.roll(mu[20:],1,axis=1))
        rng=np.random.default_rng(3);w=rng.normal(size=(2,4,4,9))*.1;v=rng.normal(size=(2,4,4))*.1
        result=run_neural(x,r,mu,w.copy(),v.copy(),np.array([4,4]),np.array([.1,.1]),1,.05,1.,.1,9)
        repeat=run_neural(x,r,mu,w.copy(),v.copy(),np.array([4,4]),np.array([.1,.1]),1,.05,1.,.1,9)
        for a,b in zip(result,repeat):np.testing.assert_array_equal(a,b)
        actions,rewards,regrets,_=result
        np.testing.assert_array_equal(rewards,r[np.arange(40),actions])
        np.testing.assert_allclose(regrets,mu.max(1)-mu[np.arange(40),actions])

    def test_counterfactual_means_do_not_change_decisions(self):
        x,r,mu=synthetic(7,40,'stationary');rng=np.random.default_rng(4)
        w=rng.normal(size=(2,4,4,9))*.1;v=rng.normal(size=(2,4,4))*.1
        for mode in [1,4]:
            args=(w.copy(),v.copy(),np.array([4,4]),np.array([.1,.1]),mode,.05,1.,.1,9)
            a=run_neural(x,r,mu,*args)[0]
            args=(w.copy(),v.copy(),np.array([4,4]),np.array([.1,.1]),mode,.05,1.,.1,9)
            b=run_neural(x,r,np.ones_like(mu)*.3,*args)[0]
            np.testing.assert_array_equal(a,b)


    def test_c_kernel_matches_numpy_reference_update(self):
        x,r,mu=synthetic(3,1,'stationary');rng=np.random.default_rng(5)
        w=rng.uniform(-.5,.5,(2,4,6,9));v=rng.uniform(-.5,.5,(2,4,6))
        widths=np.array([3,6]);rates=np.array([.1,1.])
        wc,vc=w.copy(),v.copy()
        actions,_,_,diag=run_neural(x,r,mu,wc,vc,widths,rates,1,0.,0.,.1,1,ips=True)
        h,p=forward(w,v,widths,x[0]);a=int(actions[0])
        self.assertEqual(a,int(np.argmax(p.mean(0))))
        update(w,v,widths,rates,x[0],a,r[0,a],diag[0,2],h,p,np.ones(2))
        np.testing.assert_allclose(wc,w,atol=1e-12);np.testing.assert_allclose(vc,v,atol=1e-12)


if __name__=='__main__':unittest.main()
