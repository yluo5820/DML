"""Check orchestration leakage and restart gates without creating research data."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_cluster_comparison as workflow


class ClusterWorkflowTests(unittest.TestCase):
    def test_final_collection_requires_saved_selection_and_resume_reuses_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); original=Path.cwd()
            try:
                os.chdir(root)
                def write(path,value):
                    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(json.dumps(value))
                protocol=json.loads((ROOT/'configs/ice_experiment.json').read_text())
                write('configs/ice_experiment.json',protocol)
                write('configs/can_friction_test_0.json',json.loads((ROOT/'configs/can_friction_test_0.json').read_text()))
                write('scripts/evaluate_can_baselines.py',{'mock_driver':True})
                training=root/'training'
                write(training/'status.json',{'status':'complete'})
                write(training/'manifest.json',{'frozen':True})
                for budget in protocol['budgets']:
                    write(training/f'budget-{budget}/manifest.json',{'steps':budget})
                    write(training/f'budget-{budget}/summary.json',{'complete':True})
                output=root/'results'; score_calls=[]; test_calls=[]; mutex=threading.Lock()

                def arg(command,key):
                    return command[command.index(key)+1]

                def fake_run(command,**kwargs):
                    dest=Path(arg(command,'--output'))
                    if 'scripts/collect_diffusion_natural.py' in command:
                        count=int(arg(command,'--episodes')); seed=int(arg(command,'--seed'))
                        write(dest/'summary.json',{'complete':True})
                        write(dest/'manifest.json',{'split':'calibration'})
                        for i in range(count):
                            write(dest/f'episode-{i:05d}/episode.json',{'seed':seed+i})
                    elif 'collect' in command:
                        config=json.loads(Path(arg(command,'--config')).read_text())
                        if config['split']=='heldout_test':
                            self.assertTrue((output/'selection.json').is_file())
                            self.assertEqual(config['selection_receipt_sha256'],workflow.sha256_file(output/'selection.json'))
                            with mutex: test_calls.append(config['seed'])
                        write(dest/'manifest.json',{'config':config})
                    else:
                        with mutex: score_calls.append(str(dest))
                        cohort=Path(arg(command,'--test'))
                        config=json.loads((cohort/'manifest.json').read_text())['config']
                        seeds=list(range(config['seed'],config['seed']+config['target_states']))
                        report={'evaluation_split':config['split'],'test_episode_seeds':seeds,
                            'calibration_episode_seeds':list(range(6000,6064)),
                            'omitted_calibration_episodes':[],'omitted_test_episodes':[],
                            'training':{'seeds':[11,22,33]},
                            'monitoring':{s:{'failure_AUROC':.7} for s in ['diffusion_loss','RND_11','RND_22','RND_33']},
                            'decisions':{'scorers':{s:{'selection_success':.5} for s in ['diffusion_loss','RND_11','RND_22','RND_33']}}}
                        records=[{'source_episode_id':str(seed),'state_id':str(seed)+'-40',
                            'candidate_id':str(i),'family':'nominal' if i==0 else 'alternate',
                            'success':i==0,'scores':{s:0. for s in ['diffusion_loss','RND_11','RND_22','RND_33']}}
                            for seed in seeds for i in range(6)]
                        write(dest/'comparison.json',report)
                        write(dest/'raw_scores.json',{'branch_records':records})

                def fake_combine(shards,cohort):
                    config=json.loads((shards[0]/'manifest.json').read_text())['config']
                    config['target_states']*=4
                    write(cohort/'manifest.json',{'config':config,'composition':[
                        {'manifest_sha256':workflow.sha256_file(s/'manifest.json')} for s in shards]})

                with patch.object(sys,'argv',['workflow','--training',str(training),'--output',str(output)]), \
                     patch.object(workflow.subprocess,'run',side_effect=fake_run), \
                     patch.object(workflow.subprocess,'check_output',return_value='fixed-revision'), \
                     patch.object(workflow,'combine',side_effect=fake_combine), \
                     patch.object(workflow,'audit_cohort',return_value={'status':'passed'}):
                    workflow.main()
                    self.assertEqual(len(score_calls),6)
                    self.assertEqual(len(test_calls),4)
                    frozen=(output/'selection.json').read_bytes()
                    workflow.main()
                    self.assertEqual(len(score_calls),6)
                    self.assertEqual((output/'selection.json').read_bytes(),frozen)
                    write(output/'validation-scores-600/comparison.json',{'corrupted':True})
                    with self.assertRaisesRegex(ValueError,'Scored inputs or outputs changed'):
                        workflow.main()
            finally:
                os.chdir(original)


if __name__=='__main__':
    unittest.main()
