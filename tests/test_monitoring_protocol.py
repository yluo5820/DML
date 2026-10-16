"""Calibration, undefined metrics, and input representations used in the pilot."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('sklearn'),
                     'Optional trained-baseline dependencies unavailable')
class MonitoringProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from evaluate_can_baselines import successful_threshold, monitoring_metrics
        from train_can_baselines import normalize
        cls.threshold=staticmethod(successful_threshold)
        cls.metrics=staticmethod(monitoring_metrics)
        cls.normalize=staticmethod(normalize)

    def test_calibration_uses_conservative_finite_sample_rank_and_strict_alarm(self):
        self.assertIsNone(self.threshold([1.,2.,3.]))
        self.assertEqual(self.threshold(list(range(20))),18.)
        result=self.metrics([False,False,True],[18.,19.,20.],18.)
        self.assertEqual(result['false_alarms'],1)
        self.assertEqual(result['detected_failures'],1)
        self.assertEqual(result['failure_AUROC'],1.)

    def test_one_class_and_small_calibration_do_not_fabricate_accuracy(self):
        result=self.metrics([False,False],[1.,2.],None)
        self.assertIsNone(result['failure_AUROC'])
        self.assertIsNone(result['failure_recall'])
        self.assertEqual(result['false_alarms'],0)
        for values in [[],[float('nan')]]:
            with self.assertRaises(ValueError):
                self.threshold(values)

    def test_normalization_selects_executed_slots_and_preserves_observation_order(self):
        norm={'obs_scale':np.ones(23)*2,'obs_offset':np.ones(23),
              'action_scale':np.ones(10)*3,'action_offset':np.ones(10)*4}
        obs=np.arange(46).reshape(1,2,23)
        full=np.arange(100).reshape(1,10,10)
        x,a=self.normalize(obs,full,norm)
        np.testing.assert_array_equal(x,obs.reshape(1,46)*2+1)
        np.testing.assert_array_equal(a,full[:,1:9]*3+4)


if __name__=='__main__':
    unittest.main()
