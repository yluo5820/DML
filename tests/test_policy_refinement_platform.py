import copy
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from policy_refinement_platform import (canonical, create_platform_static,
    load_platform_static, sha, verify_live_static, verify_saved_static)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


class PlatformIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle, self.screen = self.root / 'bundle', self.root / 'screen'
        self.inputs = self.bundle / 'pilot-inputs'
        self.asset_root = self.root / 'package/models/assets'
        self.asset_root.mkdir(parents=True)
        (self.asset_root / 'mesh.stl').write_bytes(b'pinned collision mesh')
        self.assets = {'mesh.stl': sha(self.asset_root / 'mesh.stl')}
        self.xml = f'<mujoco><mesh file="{self.asset_root}/mesh.stl"/></mujoco>'
        original_xml = self.xml.replace(str(self.asset_root), '/original/assets')
        self.model_hash = hashlib.sha256(original_xml.encode()).hexdigest()
        self.workspace = {'schema': 'workspace', 'position': [float(np.nextafter(1., 2.)), 0., 0.]}
        self.passive = {'schema': 'passive', 'density': 1.2}
        self.mac_workspace = {'schema': 'workspace', 'position': [1., 0., 0.]}
        write(self.inputs / 'static-workspace-collision.json', self.mac_workspace)
        write(self.inputs / 'static-robot-passive.json', self.passive)
        protocol = {'model_portability': {'original_asset_root': '/original/assets', 'assets': self.assets}}
        parent = self.inputs / 'engineering-parent'
        write(parent / 'protocol.json', protocol)
        original = {'parent_protocol_sha256': sha(parent / 'protocol.json'), 'input_hashes': {}}
        for sid in (66990, 66991):
            snapshot = parent / f'inputs/{sid}/snapshot.pkl'
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(pickle.dumps({'source': sid, 'model_hash': self.model_hash}))
            original['input_hashes'][str(sid)] = {'snapshot.pkl': sha(snapshot)}
            write(self.screen / str(sid) / 'static-workspace-collision.json', self.workspace)
            write(self.screen / str(sid) / 'static-robot-passive.json', self.passive)
        write(self.inputs / 'original-gate-reference/lock.json', original)
        gate = {'screen_passed': True, 'nonzero_passed': 32, 'nonzero_required': 32}
        write(self.screen / 'verification.json', gate)
        write(self.inputs / 'node-gate.json', gate)
        audit = {'independent_record_consistency_verified': True, 'frozen_controller_screen_passed': True,
                 'nonzero_physical_passed': 32, 'nonzero_required': 32,
                 'sources': [{'source': sid, 'exact_replay_order_verified': True,
                              'current_q_qvel_original_snapshot_verified': True} for sid in (66990, 66991)],
                 'raw_inventory': {str(p.relative_to(self.screen)): sha(p) for p in self.screen.rglob('*') if p.is_file()},
                 'static_workspace_sha256': sha(self.screen / '66990/static-workspace-collision.json'),
                 'static_passive_sha256': sha(self.screen / '66990/static-robot-passive.json')}
        self.audit = self.inputs / 'node-audit.json'
        write(self.audit, audit)
        self.output = self.inputs / 'platform-static.json'

    def create(self):
        create_platform_static(self.screen, self.audit, self.bundle, self.output)
        return load_platform_static(self.bundle)

    def live(self, platform, *, workspace=None, passive=None, xml=None):
        env = SimpleNamespace(source=66990, raw=SimpleNamespace(sim=SimpleNamespace(
            model=SimpleNamespace(get_xml=lambda: self.xml if xml is None else xml))))
        fake_package = SimpleNamespace(__file__=str(self.asset_root.parent.parent / '__init__.py'))
        with patch.dict(sys.modules, {'robosuite': fake_package}):
            return verify_live_static(env, platform,
                workspace=self.workspace if workspace is None else workspace,
                passive=self.passive if passive is None else passive)

    def test_platform_reference_is_audited_not_rounded_or_mac_substituted(self):
        platform = self.create()
        self.assertEqual(platform['workspace'], self.workspace)
        self.assertNotEqual(platform['workspace'], self.mac_workspace)
        self.assertEqual(platform['original_model_xml_sha256'], self.model_hash)
        identity = self.live(platform)
        path = self.root / 'native-model.xml'; path.write_text(self.xml)
        self.assertTrue(verify_saved_static(path, identity, self.workspace, self.passive, platform))
        self.assertEqual(identity['workspace_canonical_sha256'], canonical(self.workspace))

    def test_refuses_overwriting_platform_receipt(self):
        self.create()
        with self.assertRaisesRegex(ValueError, 'Preserve'):
            self.create()

    def test_refuses_screen_modification_after_audit(self):
        path = self.screen / '66991/static-workspace-collision.json'
        write(path, self.mac_workspace)
        with self.assertRaisesRegex(ValueError, 'changed after'):
            self.create()

    def test_refuses_disagreeing_sources_even_when_inventory_matches(self):
        path = self.screen / '66991/static-workspace-collision.json'
        write(path, self.mac_workspace)
        audit = json.loads(self.audit.read_text())
        audit['raw_inventory']['66991/static-workspace-collision.json'] = sha(path)
        write(self.audit, audit)
        with self.assertRaisesRegex(ValueError, 'source-independent'):
            self.create()

    def test_requires_all_physical_and_replay_checks(self):
        for field in ('independent_record_consistency_verified', 'frozen_controller_screen_passed'):
            with self.subTest(field=field):
                audit = json.loads(self.audit.read_text()); original = copy.deepcopy(audit)
                audit[field] = False; write(self.audit, audit)
                with self.assertRaises(ValueError): self.create()
                write(self.audit, original)
        audit = json.loads(self.audit.read_text())
        audit['sources'][1]['exact_replay_order_verified'] = False
        write(self.audit, audit)
        with self.assertRaisesRegex(ValueError, 'source/replay'):
            self.create()

    def test_receipt_rejects_frozen_mac_or_audit_modification(self):
        self.create()
        path = self.inputs / 'static-workspace-collision.json'
        original = path.read_text(); write(path, self.workspace)
        with self.assertRaisesRegex(ValueError, 'source anchor'):
            load_platform_static(self.bundle)
        path.write_text(original)
        with self.audit.open('a') as stream: stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'audit hash'):
            load_platform_static(self.bundle)

    def test_receipt_rejects_tampered_embedded_static_values(self):
        self.create()
        receipt = json.loads(self.output.read_text())
        receipt['workspace_json'] = json.dumps(self.mac_workspace)
        write(self.output, receipt)
        with self.assertRaisesRegex(ValueError, 'embedded static'):
            load_platform_static(self.bundle)

    def test_live_one_ulp_change_is_rejected(self):
        platform = self.create()
        with self.assertRaisesRegex(ValueError, 'workspace differs'):
            self.live(platform, workspace=self.mac_workspace)
        passive = copy.deepcopy(self.passive); passive['density'] = float(np.nextafter(1.2, 2.))
        with self.assertRaisesRegex(ValueError, 'passive mechanics differ'):
            self.live(platform, passive=passive)

    def test_live_asset_or_model_xml_modification_is_rejected(self):
        platform = self.create()
        with self.assertRaises(AssertionError):
            self.live(platform, xml=self.xml.replace('<mujoco>', '<mujoco model="changed">'))
        (self.asset_root / 'mesh.stl').write_bytes(b'altered mesh')
        with self.assertRaisesRegex(ValueError, 'asset hash'):
            self.live(platform)

    def test_saved_identity_and_static_data_are_recomputed(self):
        platform = self.create(); identity = self.live(platform)
        path = self.root / 'native-model.xml'; path.write_text(self.xml)
        with self.assertRaisesRegex(ValueError, 'Saved exact static'):
            verify_saved_static(path, identity, self.mac_workspace, self.passive, platform)
        identity['asset_inventory_sha256'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'asset/provenance'):
            verify_saved_static(path, identity, self.workspace, self.passive, platform)

    def test_original_snapshot_and_model_association_are_pinned(self):
        path = self.inputs / 'engineering-parent/inputs/66991/snapshot.pkl'
        snapshot = pickle.loads(path.read_bytes()); snapshot['model_hash'] = 'other model'
        path.write_bytes(pickle.dumps(snapshot))
        with self.assertRaisesRegex(ValueError, 'snapshot identity'):
            self.create()


if __name__ == '__main__':
    unittest.main()
