import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from presentation_detector import Detector,episode_mean,normalizers,fit,predict


class PresentationDetectorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(3)
        self.norm=(np.zeros(127,np.float32),np.ones(127,np.float32),np.ones(23,np.float32))

    def test_recurrent_prediction_is_causal(self):
        model=Detector('predictive_gru',16,*self.norm).eval()
        x=torch.randn(3,16,127);changed=x.clone();changed[:,6:]+=100
        with torch.no_grad():
            actual=model(x)[0][:,:6];other=model(changed)[0][:,:6]
        torch.testing.assert_close(actual,other,rtol=0,atol=0)

    def test_state_only_ignores_actions(self):
        model=Detector('state_mlp',16,*self.norm).eval()
        x=torch.randn(3,16,127);changed=x.clone();changed[:,:,46:126]+=100
        torch.testing.assert_close(model(x)[0],model(changed)[0],rtol=0,atol=0)

    def test_gru_arms_have_identical_initial_weights(self):
        torch.manual_seed(11);a=Detector('action_gru',16,*self.norm)
        torch.manual_seed(11);b=Detector('predictive_gru',16,*self.norm)
        for key,value in a.state_dict().items(): torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)

    def test_loss_weights_episodes_not_duration(self):
        loss=torch.tensor([[1.,1.,9.],[3.,3.,3.]])
        mask=torch.tensor([[True,False,False],[True,True,True]])
        self.assertEqual(float(episode_mean(loss,mask)),2.)

    def test_tiny_fit_and_reload(self):
        rng=np.random.default_rng(42)
        def data(n):
            return {'x':rng.normal(size=(n,16,127)).astype(np.float32),'delta':rng.normal(size=(n,16,23)).astype(np.float32),
                    'y':np.arange(n,dtype=np.float32)%2,'valid':np.ones((n,16),bool),
                    'future_valid':np.ones((n,16),bool),'milestone':np.tile(np.isin(np.arange(16),[5,10,15]),(n,1))}
        train,valid=data(12),data(8);norm=normalizers(train,.01)
        config={'models':{'hidden':16,'lr':.001,'weight_decay':.01,'auxiliary_prediction_weight':.1,
                         'batch_episodes':4,'maximum_epochs':3,'patience':2}}
        for method in ['state_mlp','action_mlp','action_gru','predictive_gru']:
            model,receipt=fit(method,11,train,valid,config,norm)
            self.assertTrue(np.isfinite(predict(model,valid)).all())
            copy=Detector(method,16,*norm);copy.load_state_dict(model.state_dict())
            np.testing.assert_array_equal(predict(copy,valid),predict(model,valid))
            self.assertLessEqual(receipt['best_epoch'],receipt['completed_epoch'])


if __name__=='__main__': unittest.main()
