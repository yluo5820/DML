import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from action_representation_study import matched_heads,action_coordinates,build_features,positions,losses,fit,digest_state
from paired_supervision import objective

class RepresentationTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1)

 def test_coordinates_information_scale_and_nominal(self):
  rng=np.random.default_rng(9);p=rng.normal(size=(7,5,24));mu=rng.normal(size=24)
  n,a,r=action_coordinates(p,mu,.01)
  np.testing.assert_allclose(a,n[:,None]+r,atol=5e-5,rtol=1e-6)
  np.testing.assert_array_equal(r[:,0],np.zeros((7,24)))
  p[:]=p[:,:1];p[:,1,0]+=0.01
  self.assertTrue(np.allclose(action_coordinates(p,mu,.01)[2][:,1,0],1.0))

 def test_same_functions_capacity_and_chain_rule(self):
  models=matched_heads(11,64,50000);a=models['absolute'].double();r=models['relative'].double()
  with torch.no_grad():r.net[0].weight[:,64:88].copy_(a.net[0].weight[:,64:88]+a.net[0].weight[:,88:112])
  torch.manual_seed(4);ctx=torch.randn(4,5,64,dtype=torch.double);n=torch.randn(4,1,24,dtype=torch.double).expand(4,5,24);delta=torch.randn(4,5,24,dtype=torch.double)
  xa=torch.cat([ctx,n,n+delta],-1);xr=torch.cat([ctx,n,delta],-1)
  torch.testing.assert_close(a(xa),r(xr),atol=1e-12,rtol=1e-12)
  self.assertEqual(sum(p.numel() for p in a.parameters()),11457)
  self.assertEqual(sum(p.numel() for p in r.parameters()),11457)
  y=torch.randint(0,2,(4,5,8)).double();losses(a(xa),y)[0].backward();losses(r(xr),y)[0].backward()
  ga=a.net[0].weight.grad;gr=r.net[0].weight.grad
  torch.testing.assert_close(ga[:,:64],gr[:,:64],atol=1e-12,rtol=1e-10)
  torch.testing.assert_close(ga[:,64:88],gr[:,64:88],atol=1e-12,rtol=1e-10)
  torch.testing.assert_close(ga[:,88:112],gr[:,64:88]+gr[:,88:112],atol=1e-12,rtol=1e-10)

 def test_objective_matches_original_value_and_gradient(self):
  torch.manual_seed(7);l=torch.randn(8,5,requires_grad=True);y=torch.randint(0,2,(8,5,8)).float()
  expected=objective(l,y,'P')[0];actual=losses(l,y)[0]
  torch.testing.assert_close(actual,expected,rtol=0,atol=0)
  torch.testing.assert_close(torch.autograd.grad(actual,l,retain_graph=True)[0],torch.autograd.grad(expected,l)[0],rtol=0,atol=0)

 def test_history_guard_and_feature_context(self):
  rng=np.random.default_rng(3);x=np.repeat(rng.normal(size=(2,1,6,127)).astype(np.float32),5,axis=1)
  pos=positions(x);context=rng.normal(size=(2,64));norm={'context_mean':np.zeros(64),'context_scale':np.ones(64),'nominal_mean':np.zeros(24)}
  f=build_features(context,pos,norm,{'physical_scale_m':.01})
  np.testing.assert_array_equal(f['absolute'][...,:88],f['relative'][...,:88])
  x[0,1,0,0]+=1
  with self.assertRaises(AssertionError):positions(x)

 def test_training_only_phase_uses_final_iterate_and_preserves_initial(self):
  initial=matched_heads(11,64,50000)['absolute'];before=digest_state(initial.state_dict())
  x=torch.randn(4,5,112);y=torch.randint(0,2,(4,5,8)).float();cfg={'gradient_clip':5.,'fit16':{'lr':.001,'weight_decay':0.,'updates':2,'record_updates':[0,1,2]}}
  model,receipt=fit(initial,x,y,cfg,'fit16',11)
  self.assertEqual(before,digest_state(initial.state_dict()));self.assertEqual(receipt['selected_step'],2)
  self.assertEqual(receipt['updates'],2);self.assertTrue(all('selection' not in h for h in receipt['history']))
  self.assertNotEqual(before,digest_state(model.state_dict()))

if __name__=='__main__':unittest.main()
