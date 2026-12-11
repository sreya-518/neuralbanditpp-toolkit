import unittest
import numpy as np
from nonlinear_model import features,head_forward,update,nonlinear_run,parameter_count


class NonlinearTests(unittest.TestCase):
    def test_gradients_and_feedback_isolation(self):
        rng=np.random.default_rng(22);row=np.array([1.,0.,1.])
        trunk=rng.uniform(-.4,.4,(3,3));hi=rng.uniform(-.4,.4,(2,2,3))
        ho=rng.uniform(-.4,.4,(2,2));before=(trunk.copy(),hi.copy(),ho.copy())
        def loss(t,i,o):
            q=head_forward(features(row,t,3),i[1],o[1],3)[1]
            return (1.-q)**2/2
        eps=1e-6
        for group,index in [(0,(0,0)),(1,(1,0,0)),(2,(1,0))]:
            plus=[a.copy() for a in before];minus=[a.copy() for a in before]
            plus[group][index]+=eps;minus[group][index]-=eps
            derivative=(loss(*plus)-loss(*minus))/(2*eps)
            result=[a.copy() for a in before]
            update(row,1,1.,.25,*result,3,.01,100.)
            self.assertAlmostEqual(result[group][index]-before[group][index],-.01/.25*derivative,places=9)
        result=[a.copy() for a in before];update(row,1,1.,.25,*result,3,.01,100.)
        np.testing.assert_array_equal(result[1][0],before[1][0])
        np.testing.assert_array_equal(result[2][0],before[2][0])
        self.assertFalse(np.array_equal(result[0],before[0]))

    def test_determinism_and_counts(self):
        x=np.ones((7,3),dtype=np.uint8);y=np.arange(7);order=np.arange(7)
        sizes=np.array([1,3]);rates=np.array([.01,.1])
        args=(x,y,order,0,100,sizes,rates,13,.005,.1,30,100.,8)
        a=nonlinear_run(*args);b=nonlinear_run(*args)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[2].sum(),100)
        self.assertTrue(np.all(np.isfinite(a[1])))
        self.assertEqual(parameter_count([1,5,25,50,100]*3,94),82290)


if __name__=='__main__':unittest.main()
