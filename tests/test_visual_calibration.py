import unittest
import numpy as np
import torch

from dml_pilot.paper_baselines.calibration import fit_functional_band, band_alarms, fit_positive_affine, calibrated_probabilities
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator, masked_progress_loss


class VisualCalibrationTests(unittest.TestCase):
    def test_band_uses_reference_and_finite_sample_order(self):
        ref = np.array([[.1,.2],[.3,.4]])
        cal = np.array([[.2,.3],[.4,.5],[.6,.7]])
        band = fit_functional_band(ref,cal,alpha=.25,scale_floor=.02)
        self.assertEqual(band['order_statistic'],3)
        np.testing.assert_allclose(band['mean'],[.2,.3])
        np.testing.assert_allclose(band['threshold'],[.6,.7])
        np.testing.assert_array_equal(band_alarms([[.59,.69],[.61,.71]],band),[False,True])

    def test_too_small_calibration_is_not_faked(self):
        ref = [[.1,.1],[.1,.1]]
        band = fit_functional_band(ref,[[.1,.2]],alpha=.1,scale_floor=.02)
        self.assertIsNone(band['threshold'])
        self.assertEqual(band['status'],'unbounded_insufficient_calibration')
        np.testing.assert_array_equal(band_alarms([[1.,1.]],band),[False])

    def test_positive_calibration_preserves_rank_and_single_class_is_explicit(self):
        x=np.array([-4.,-2.,-1.,0.,1.,2.,4.]);y=np.array([0.,0.,1.,0.,1.,1.,1.])
        result=fit_positive_affine(x,y)
        self.assertTrue(result['fitted']);self.assertGreater(result['slope'],0)
        self.assertTrue((np.diff(calibrated_probabilities(x,result))>0).all())
        one=fit_positive_affine(x,np.ones_like(x))
        self.assertFalse(one['fitted']);self.assertEqual(one['reason'],'single_class_calibration')

    def test_progress_updates_shared_representation_without_invalid_padding_gradients(self):
        torch.manual_seed(23);torch.set_num_threads(1)
        m=ProgressRiskEvaluator().eval()
        z=torch.randn(2,3,1408);z[0,2]=float('nan')
        valid=torch.tensor([[True,True,False],[True,True,True]])
        out=m(z,z,torch.ones(2,3),valid)
        loss=masked_progress_loss(out['progress_logits'],torch.zeros(2,3),valid)
        loss.backward()
        grad=m.shared_adapter[-1].weight.grad
        self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(),0)
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None))


if __name__=='__main__':unittest.main()
