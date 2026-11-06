import unittest
import numpy as np
import torch
from dml_pilot.paper_baselines.visual_features import decision_prefix,readout_features
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator

class ToyPredictor(torch.nn.Module):
    context_frames=8
    def forward(self,z,a):return z+a.sum(-1)[...,None,None]
    def candidate_prefixes(self,z,a,c):
        last=z[-1][None].expand(len(c),-1,-1)
        return torch.stack([last+c[:,:i+1].sum((1,2))[:,None,None] for i in range(c.shape[1])],1)

class FeaturesTest(unittest.TestCase):
    def test_future_observations_and_actions_are_ignored(self):
        z=np.arange(29*2*3).reshape(29,2,3).astype('f');a=np.arange(68*7).reshape(68,7).astype('f')
        expected=decision_prefix(z,np.arange(40,69),a)
        z[21:]=np.nan;a[60:]=np.nan
        actual=decision_prefix(z,np.arange(40,69),a)
        for x,y in zip(actual,expected):np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):decision_prefix(z,np.arange(41,70),a)
    def test_branch_order_independence_and_last_command(self):
        p=ToyPredictor().eval();z=torch.arange(21*2*3).reshape(21,2,3).float();a=torch.zeros(20,7)
        c=torch.zeros(3,6,7);c[1,-1,0]=1;c[2,0,0]=2
        f=readout_features(p,z,a,c);g=readout_features(p,z,a,c.flip(0))
        torch.testing.assert_close(f['predicted'],g['predicted'].flip(0),rtol=0,atol=0)
        torch.testing.assert_close(f['predicted'][0,:-1],f['predicted'][1,:-1],rtol=0,atol=0)
        self.assertTrue(torch.all(f['predicted'][1,-1]>f['predicted'][0,-1]))
        self.assertEqual(tuple(f['predicted'].shape),(3,26,3));self.assertEqual(len(f['observed']),21)
        self.assertEqual(f['predicted_steps'].tolist(),list(range(41,67)))
    def test_observed_and_imagined_lengths_can_differ(self):
        torch.set_num_threads(1);m=ProgressRiskEvaluator().eval()
        obs=torch.randn(1,21,1408);pred=torch.randn(1,26,1408)
        with torch.no_grad():
            p=m.observed_progress(obs,torch.ones(1,21,dtype=torch.bool))
            q=m.predicted_risk(pred,torch.full((1,26),.8),torch.ones(1,26,dtype=torch.bool))
        self.assertEqual(tuple(p.shape),(1,21));self.assertEqual(tuple(q.shape),(1,26))
if __name__=='__main__':unittest.main()
