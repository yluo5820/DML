"""Parallel collection keeps episode identity and split boundaries intact."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from dml_pilot.engine import collect,load_records
from dml_pilot.fixture_backend import FixtureBackend
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from combine_can_shards import combine


class ShardTest(unittest.TestCase):
    def collect(self,path,seed,split='heldout_test'):
        config={'backend':'fixture','seed':seed,'horizon':30,'source_steps':[5],
                'target_states':1,'max_episodes':1,'perturbation_magnitude':.5,
                'order_check_states':1,'replay_tolerance':0.,'bootstrap_repetitions':10,
                'episode_id_from_seed':True,'split':split}
        with contextlib.redirect_stdout(io.StringIO()):
            collect(FixtureBackend(),config,path)
        return path

    def test_composition_preserves_records_and_global_episode_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);a=self.collect(p/'a',10);b=self.collect(p/'b',11)
            before=load_records(a)[0]+load_records(b)[0]
            summary=combine([a,b],p/'cohort')
            self.assertEqual(summary['n_source_episodes'],2)
            self.assertEqual(summary['n_states'],2)
            self.assertEqual(load_records(p/'cohort')[0],before)
            self.assertEqual({r['source_episode_id'] for r in before},{'episode-00010','episode-00011'})
            self.assertEqual({r['split'] for r in before},{'heldout_test'})
            self.assertTrue((p/'cohort/episodes/episode-00010').is_symlink())

    def test_duplicate_and_mixed_split_shards_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);a=self.collect(p/'a',10);b=self.collect(p/'b',11,'development')
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                combine([a,a],p/'duplicate')
            with self.assertRaisesRegex(ValueError,'identical protocol'):
                combine([a,b],p/'mixed')


if __name__=='__main__':unittest.main()
