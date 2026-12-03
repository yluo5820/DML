import copy
import tempfile
import unittest
from pathlib import Path
from visual_fullbank_common import read,write,sha
from visual_fullbank_shards import contract,scoped_config,shard_gate,assemble,verify_shared,relative_link


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read('configs/visual_fullbank_2026-11-27.json')

    def test_all_sources_exactly_once_and_order_checks_retained(self):
        self.assertTrue(contract(self.cfg))
        a,b=[scoped_config(self.cfg,i) for i in (0,1)]
        self.assertEqual(a['source_ids']+b['source_ids'],list(range(67000,67128)))
        self.assertEqual(set(a['source_ids'])&set(b['source_ids']),set())
        self.assertEqual(a['order_checks'],[67000]);self.assertEqual(b['order_checks'],[67064])
        for c in (a,b):
            self.assertEqual(c['futures'],list(range(100,116)))
            self.assertEqual(c['candidates'],32); self.assertEqual(c['inference_batches'],[4,12])
        self.assertEqual(self.cfg['source_ids'],list(range(67000,67128)))

    def test_rejects_science_reassignment_or_safety_changes(self):
        variants=[]
        c=copy.deepcopy(self.cfg);c['source_ids'].pop();variants.append(c)
        c=copy.deepcopy(self.cfg);c['gate']['time_safety_multiplier']=1.;variants.append(c)
        c=copy.deepcopy(self.cfg);c['execution_plan']['shards'][1][0]=67000;variants.append(c)
        c=copy.deepcopy(self.cfg);c['execution_plan']['shards'][0].reverse();variants.append(c)
        c=copy.deepcopy(self.cfg);c['inference_batches']=[16];variants.append(c)
        c=copy.deepcopy(self.cfg);c['policy_sha256']='0'*64;variants.append(c)
        for c in variants:
            with self.assertRaises(AssertionError): contract(c)

    def test_resource_extension_bounded_and_both_attempts_counted(self):
        self.assertEqual(self.cfg['execution_plan']['max_cumulative_gpu_seconds'],86819)
        for change in ('wall','prior','cap'):
            c=copy.deepcopy(self.cfg)
            if change=='wall':c['resources']['wall_seconds']=57601
            elif change=='prior':c['pipeline']['previous_gpu_seconds']=207
            else:c['execution_plan']['max_new_gpu_seconds']=100000
            with self.assertRaises(AssertionError):contract(c)

    def test_gate_keeps_all_samples_and_fixed_margin(self):
        profile=dict(pair_samples=[dict(pair_wall_seconds=7.,serialization_seconds=.2,group_chunks=[18,18]) for _ in range(8)],
                     sources=[dict(source_setup_seconds=9.),dict(source_setup_seconds=2.)],cold_start_seconds=5.)
        space=dict(free_bytes=15*1024**3,free_inodes=9000)
        expected=((7.2*57/18)*1040+64*9)*1.15+2100
        for i in (0,1):
            gate=shard_gate(self.cfg,i,profile,42000,space)
            self.assertTrue(gate['passed']);self.assertAlmostEqual(gate['projected_seconds'],expected)
            self.assertEqual(gate['pair_groups'],1040)
            self.assertFalse(shard_gate(self.cfg,i,profile,expected-1,space)['passed'])
        profile['pair_samples'][-1]['pair_wall_seconds']=20
        self.assertFalse(shard_gate(self.cfg,0,profile,42000,space)['passed'])
        profile['pair_samples'].pop()
        with self.assertRaises(AssertionError):shard_gate(self.cfg,0,profile,42000,space)

    def test_storage_reserves_remain_enforced(self):
        p=dict(pair_samples=[dict(pair_wall_seconds=1.,serialization_seconds=.1,group_chunks=[18,18]) for _ in range(8)],
               sources=[dict(source_setup_seconds=1.)],cold_start_seconds=0.)
        self.assertFalse(shard_gate(self.cfg,1,p,42000,dict(free_bytes=6*1024**3,free_inodes=9000))['passed'])
        self.assertFalse(shard_gate(self.cfg,1,p,42000,dict(free_bytes=15*1024**3,free_inodes=5255))['passed'])

    def fixture(self,root):
        shared=root/'shared';write(shared/'protocol.json',self.cfg)
        entries=[]
        for source in self.cfg['source_ids']+self.cfg['engineering_sources']:
            path=shared/'inputs'/str(source)/'choice.json';write(path,dict(source=source))
            entries.append(dict(source=source,files={'choice.json':sha(path)}))
        write(shared/'input-manifest.json',dict(sources=entries,created_unix=1.))
        for i in (0,1):
            part=root/'shards'/str(i);write(part/'protocol.json',self.cfg)
            write(part/'shard-verification.json',dict(passed=True,shard_index=i))
            (part/'receipts').mkdir();write(part/'engineering/verification.json',dict(passed=True))
            rows=[dict(source=s) for s in self.cfg['execution_plan']['shards'][i]]
            for row in rows:write(part/'sources'/str(row['source'])/'complete.json',row)
            write(part/'collection.json',dict(sources=rows))
            write(part/'throughput.json',dict(passed=True,projected_seconds=30000))
            write(part/'collection-start.json',dict(started_unix=100.+i*50000))

    def test_portable_assembly_preserves_source_identity_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);verify_shared(root/'shared',self.cfg)
            combined=assemble(root)
            self.assertEqual([r['source'] for r in read(combined/'collection.json')['sources']],list(range(67000,67128)))
            for source in self.cfg['source_ids']:
                self.assertEqual(read(combined/'sources'/str(source)/'complete.json')['source'],source)
                self.assertFalse((combined/'sources'/str(source)).readlink().is_absolute())
            self.assertEqual(read(combined/'collection-start.json')['started_unix'],100.)
            self.assertEqual(read(combined/'collection-start.json')['original_shard_start_hashes'],
                             [sha(root/'shards'/str(i)/'collection-start.json') for i in (0,1)])
            with self.assertRaises(AssertionError):assemble(root)
            write(root/'shared/inputs/67000/choice.json',dict(source=0))
            with self.assertRaises(AssertionError):verify_shared(root/'shared',self.cfg)

    def test_cannot_assemble_missing_or_misassigned_half(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'shards/1/collection.json';row=read(path);row['sources'].pop();write(path,row)
            with self.assertRaises(AssertionError):assemble(root)
            self.assertFalse((root/'combined').exists())

    def test_links_work_through_symlinked_workspace_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); actual=root/'deep/actual';actual.mkdir(parents=True)
            alias=root/'alias';alias.symlink_to(actual,target_is_directory=True)
            write(root/'source.json',dict(value=1))
            relative_link(root/'source.json',alias/'linked.json')
            self.assertEqual(read(alias/'linked.json'),dict(value=1))


if __name__=='__main__':unittest.main()
