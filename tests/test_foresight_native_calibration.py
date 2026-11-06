import unittest
import numpy as np
from dml_pilot.paper_baselines.foresight import functional_band,paper_band_alarms

class NativeCalibrationTest(unittest.TestCase):
    def test_calibration_mean_and_inclusive_latched_alarm(self):
        curves=np.array([[.1,.2],[.2,.3],[.3,.4]])
        band=functional_band(curves,np.array([.1,.1]),alpha=.5,quantile_method='linear')
        np.testing.assert_allclose(band['mean'],[.2,.3])
        scores=np.array([[.2,.1],[.1,.3],[.1,.1]])
        result=paper_band_alarms(scores,np.array([.2,.3]))
        np.testing.assert_array_equal(result['first_crossing_index'],[0,1,-1])
        np.testing.assert_array_equal(result['latched'],[[True,True],[False,True],[False,False]])
    def test_misaligned_grid_is_rejected(self):
        with self.assertRaises(ValueError):paper_band_alarms([[.1,.2]],[.2])
        with self.assertRaises(ValueError):paper_band_alarms([[np.nan,.2]],[.2,.3])
if __name__=='__main__':unittest.main()
