import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import geometry_fresh as geometry
import report_geometry_fresh as reporting
import run_geometry_fresh as runner
import audit_geometry_fresh as audit


class GeometryFreshTests(unittest.TestCase):
    def test_common_selection_rule_includes_zero_and_breaks_ties_earlier(self):
        history=[{'update':s,'selection':{'difference_mse':1.}} for s in geometry.STEPS]
        self.assertEqual(geometry.select_update(history),0)
        history[3]['selection']['difference_mse']=.5
        history[5]['selection']['difference_mse']=.5
        self.assertEqual(geometry.select_update(history[::-1]),50)
        history[2]['selection']['difference_mse']=float('nan')
        with self.assertRaises(AssertionError):geometry.select_update(history)

    def test_protocol_rejects_shrunk_or_reused_test_allocation(self):
        cfg=json.loads(Path('configs/geometry_fresh_2026-11-01.json').read_text());runner.validate(cfg)
        bad=copy.deepcopy(cfg);bad['test_seeds']=bad['test_seeds'][:-1]
        with self.assertRaises(AssertionError):runner.validate(bad)
        bad=copy.deepcopy(cfg);bad['test_seeds'][0]=28000
        with self.assertRaises(AssertionError):runner.validate(bad)

    def test_probability_metric_applies_sigmoid_after_ensemble(self):
        members=np.array([[[10.,0.,0.,0.,0.],[-1.,0.,0.,0.,0.],[-1.,0.,0.,0.,0.]]])
        y=np.zeros((1,5,8));pred=members.mean(1)
        expected=(.5-expit(8/3))**2
        np.testing.assert_allclose(reporting.effect_mse(pred,y),expected)
        self.assertNotAlmostEqual(expected,(.5-expit(members).mean(1)[0,0])**2)

    def test_split_half_uses_only_opposite_outcomes(self):
        y=np.zeros((1,5,8));y[0,1]=1
        np.testing.assert_allclose(reporting.exhaustive_split_half(y),np.ones((1,8)))
        # An action that succeeds on one unique future is never selected using the opposite half containing no success.
        y=np.zeros((1,5,8));y[0,1,0]=1
        np.testing.assert_allclose(reporting.exhaustive_split_half(y),np.zeros((1,8)))

    def test_allocation_and_early_success_weights_and_pair_counts(self):
        cfg=json.loads(Path('configs/geometry_fresh_2026-11-01.json').read_text());cfg['bootstrap_repetitions']=200
        y=np.zeros((5,8));y[1]=1
        def scores(index):
            s=np.zeros((3,5));s[:,index]=1
            return {'member_success_logits':s.tolist(),'member_choices':[index]*3,'choice':index}
        raw={'sources':[{'seed':29000,'outcomes':y.tolist(),'scores':{'absolute':scores(0),'object_centered':scores(1)}}],
             'early_success_exclusions':list(range(29001,29128))}
        selected={'updates':{'absolute':250,'object_centered':100},'constant_choice':0}
        result,values=reporting.analyze(raw,cfg,selected)
        raw['outcomes_all_allocated']=values
        self.assertTrue(audit.audit_statistics(raw,result,cfg,selected)['passed'])
        self.assertEqual(result['primary']['difference'],1/128)
        self.assertEqual(result['primary']['rescued_futures'],8)
        self.assertEqual(result['primary']['lost_futures'],0)
        self.assertEqual(result['methods']['object_centered']['success_rate'],1)
        self.assertEqual(result['methods']['absolute']['concordance']['informative_sources'],1)
        raw['early_success_exclusions'].pop()
        with self.assertRaises(AssertionError):reporting.analyze(raw,cfg,{'updates':{},'constant_choice':0})


if __name__=='__main__':unittest.main()
