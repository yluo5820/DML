import copy
import unittest

from dml_pilot.experiment import choose_configurations, compare_choices, chosen_outcomes


class ExperimentTests(unittest.TestCase):
    def reports(self):
        rows = {}
        for budget in [600,3000,10000]:
            rows[budget] = {'evaluation_split':'model_selection_validation','test_episode_seeds':[7000,7001],
                'training':{'seeds':[11,22,33]},
                'monitoring':{k:{'failure_AUROC':.7} for k in ['diffusion_loss','RND_11','RND_22','RND_33']},
                'decisions':{'scorers':{k:{'selection_success':.5} for k in ['diffusion_loss','RND_11','RND_22','RND_33']}}}
        return rows

    def test_seed_averaging_and_distinct_selection_rules(self):
        reports = self.reports()
        for s in [11,22,33]:
            reports[3000]['monitoring'][f'RND_{s}']['failure_AUROC']=.8
        reports[10000]['monitoring']['RND_11']['failure_AUROC']=1.
        result = choose_configurations(reports)
        self.assertEqual(result['by_monitoring']['budget'],3000)
        self.assertEqual(result['by_utility']['method'],'diffusion_loss')

    def test_ties_and_test_leakage(self):
        reports = self.reports()
        self.assertEqual(choose_configurations(reports)['by_monitoring']['method'],'diffusion_loss')
        reports[600]['evaluation_split']='heldout_test'
        with self.assertRaisesRegex(ValueError,'validation'):
            choose_configurations(reports)

    def test_paired_difference_and_nominal_tie_break(self):
        bank=[]
        for ep in ['one','two']:
            for i in range(6):
                bank.append({'source_episode_id':ep,'state_id':ep+'-40','candidate_id':str(i),
                    'family':'nominal' if i==0 else 'alternate','success':i==0,
                    'scores':{'diffusion_loss':0.,'RND_11':float(i==1),'RND_22':float(i==1),'RND_33':float(i==1)}})
        _, values = chosen_outcomes(bank,'diffusion_loss')
        self.assertEqual(values.tolist(),[[1.],[1.]])
        raw={600:{'branch_records':bank},3000:{'branch_records':copy.deepcopy(bank)}}
        result=compare_choices(raw,{'by_monitoring':{'method':'RND','budget':3000},
                                   'by_utility':{'method':'diffusion_loss','budget':None}})
        self.assertEqual(result['utility_minus_monitoring'],1.)
        self.assertEqual(result['paired_episode_bootstrap_95pct'],[1.,1.])


if __name__ == '__main__':
    unittest.main()
