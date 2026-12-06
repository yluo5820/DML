"""Bind compiled static mechanics to the independently verified local platform.

The scientific source model and assets remain pinned exactly.  MuJoCo compiler
outputs are compared exactly within a platform, rather than comparing a Linux
compilation's float serialization to a different Mac compilation.  This module
does not round values, introduce a numerical tolerance, or replace live inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np

SOURCES = (66990, 66991)
STATIC_FILES = {'workspace': 'static-workspace-collision.json',
                'passive': 'static-robot-passive.json'}
RECEIPT = Path('pilot-inputs/platform-static.json')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def _anchors(bundle):
    """Reconstruct the existing source model identity; no new reference fitting."""
    bundle = Path(bundle)
    original = read(bundle / 'pilot-inputs/original-gate-reference/lock.json')
    parent = bundle / 'pilot-inputs/engineering-parent'
    protocol = read(parent / 'protocol.json')
    require(sha(parent / 'protocol.json') == original['parent_protocol_sha256'],
            'Original parent protocol identity')
    portability = protocol['model_portability']
    require(bool(portability['assets']) and bool(portability['original_asset_root']),
            'Original model asset identity is required')
    snapshot_hashes, model_hashes = {}, []
    for source in SOURCES:
        path = parent / 'inputs' / str(source) / 'snapshot.pkl'
        digest = sha(path)
        require(digest == original['input_hashes'][str(source)]['snapshot.pkl'],
                'Original engineering snapshot identity')
        # These are hash-checked, locally generated simulator snapshots.
        snapshot = pickle.loads(path.read_bytes())
        require(snapshot['source'] == source, 'Original engineering source')
        snapshot_hashes[str(source)] = digest
        model_hashes.append(snapshot['model_hash'])
    require(len(set(model_hashes)) == 1, 'Excluded sources must share one frozen source model')
    files = [Path('pilot-inputs/original-gate-reference/lock.json'),
             Path('pilot-inputs/engineering-parent/protocol.json')]
    files.extend(Path('pilot-inputs') / name for name in STATIC_FILES.values())
    return {'frozen_file_sha256': {str(p): sha(bundle / p) for p in files},
            'original_snapshot_sha256': snapshot_hashes,
            'original_model_xml_sha256': model_hashes[0],
            'model_portability': portability}


def _audit_contract(audit):
    require(audit.get('independent_record_consistency_verified') is True
            and audit.get('frozen_controller_screen_passed') is True,
            'Independent platform controller audit must pass')
    require(audit.get('nonzero_physical_passed') == 32
            and audit.get('nonzero_required') == 32,
            'All32 excluded nonzero motions must pass')
    require([row['source'] for row in audit['sources']] == list(SOURCES),
            'Exact excluded platform sources required')
    require(all(row.get('exact_replay_order_verified') is True
                and row.get('current_q_qvel_original_snapshot_verified') is True
                for row in audit['sources']), 'Platform source/replay checks must pass')
    require(bool(audit['raw_inventory']), 'Independent raw inventory required')


def create_platform_static(screen, audit_path, bundle, output):
    """Create a new immutable receipt only from a fully audited node screen."""
    screen, audit_path, bundle, output = map(Path, (screen, audit_path, bundle, output))
    require(not output.exists(), 'Preserve existing platform receipt')
    audit = read(audit_path)
    _audit_contract(audit)
    require(sha(audit_path) == sha(bundle / 'pilot-inputs/node-audit.json'),
            'Platform audit differs from staged audit')
    actual = {str(p.relative_to(screen)): sha(p) for p in sorted(screen.rglob('*')) if p.is_file()}
    require(actual == audit['raw_inventory'], 'Platform screen changed after independent audit')
    gate = read(bundle / 'pilot-inputs/node-gate.json')
    require(gate.get('screen_passed') is True and gate.get('nonzero_passed') == 32
            and gate.get('nonzero_required') == 32, 'Platform controller screen must pass')
    require(actual.get('verification.json') == sha(bundle / 'pilot-inputs/node-gate.json'),
            'Staged node gate differs from audited screen')
    records = {}
    for key, filename in STATIC_FILES.items():
        paths = [screen / str(source) / filename for source in SOURCES]
        data = [p.read_bytes() for p in paths]
        require(data[0] == data[1], 'Platform static metadata must be source-independent: ' + key)
        digest = hashlib.sha256(data[0]).hexdigest()
        require(digest == audit['static_' + key + '_sha256'],
                'Platform metadata is not bound to audit: ' + key)
        records[key + '_json'] = data[0].decode('utf-8')
        records[key + '_sha256'] = digest
        records[key + '_canonical_sha256'] = canonical(json.loads(data[0]))
    receipt = {'schema': 'dml-policy-refinement-platform-static-v1',
               'created_unix': time.time(), 'engineering_sources': list(SOURCES),
               'scope': 'Exact source XML/assets and exact same-platform compiled static metadata; no numerical tolerance or substituted live inputs.',
               'node_audit_sha256': sha(audit_path),
               'node_gate_sha256': sha(bundle / 'pilot-inputs/node-gate.json'),
               'screen_inventory_sha256': canonical(audit['raw_inventory']),
               **_anchors(bundle), **records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return receipt


def load_platform_static(bundle):
    """Verify receipt bindings on each load, including the retained Mac records."""
    bundle = Path(bundle)
    path = bundle / RECEIPT
    receipt = read(path)
    require(receipt['schema'] == 'dml-policy-refinement-platform-static-v1'
            and receipt['engineering_sources'] == list(SOURCES), 'Platform receipt schema/cohort')
    for key, value in _anchors(bundle).items():
        require(receipt[key] == value, 'Frozen platform source anchor changed: ' + key)
    audit_path = bundle / 'pilot-inputs/node-audit.json'
    require(sha(audit_path) == receipt['node_audit_sha256'], 'Platform audit hash changed')
    require(sha(bundle / 'pilot-inputs/node-gate.json') == receipt['node_gate_sha256'],
            'Platform gate hash changed')
    audit = read(audit_path)
    _audit_contract(audit)
    require(canonical(audit['raw_inventory']) == receipt['screen_inventory_sha256'],
            'Platform audit inventory changed')
    require(audit['raw_inventory'].get('verification.json') == receipt['node_gate_sha256'],
            'Platform gate is not the audited gate')
    for key, filename in STATIC_FILES.items():
        raw = receipt[key + '_json'].encode('utf-8')
        digest = hashlib.sha256(raw).hexdigest()
        require(digest == receipt[key + '_sha256'] == audit['static_' + key + '_sha256'],
                'Platform embedded static metadata changed: ' + key)
        require(all(audit['raw_inventory'].get(f'{source}/{filename}') == digest for source in SOURCES),
                'Both excluded sources must bind the same static metadata: ' + key)
        require(canonical(json.loads(raw)) == receipt[key + '_canonical_sha256'],
                'Platform canonical static metadata changed: ' + key)
        receipt[key] = json.loads(raw)
    receipt['_receipt_sha256'] = sha(path)
    return receipt


def _verify_xml(xml, current_root, platform):
    from visual_fullbank_runtime import relocated_xml
    portability = platform['model_portability']
    relocated_xml(xml, current_root, portability['original_asset_root'],
                  platform['original_model_xml_sha256'], portability['assets'])


def verify_live_static(env, platform, *, workspace=None, passive=None):
    """Reject any live source or compiled-metadata drift, including one ULP."""
    import robosuite
    from diagnose_refinement_controller import static_workspace_metadata, static_passive_metadata
    root = Path(robosuite.__file__).parent / 'models/assets'
    assets = platform['model_portability']['assets']
    require(all(sha(root / name) == digest for name, digest in assets.items()),
            'Live native simulator asset hash changed')
    xml = env.raw.sim.model.get_xml()
    _verify_xml(xml, root, platform)
    workspace = static_workspace_metadata(env) if workspace is None else workspace
    passive = static_passive_metadata(env) if passive is None else passive
    require(canonical(workspace) == platform['workspace_canonical_sha256'],
            'Live workspace differs from audited same-platform reference')
    require(canonical(passive) == platform['passive_canonical_sha256'],
            'Live passive mechanics differ from audited same-platform reference')
    return {'schema': 'dml-policy-refinement-platform-use-v1', 'source': int(env.source),
            'platform_receipt_sha256': platform['_receipt_sha256'],
            'current_xml_sha256': hashlib.sha256(xml.encode()).hexdigest(),
            'original_model_xml_sha256': platform['original_model_xml_sha256'],
            'current_asset_root': str(root), 'asset_count': len(assets),
            'asset_inventory_sha256': canonical(assets), 'asset_hashes_verified': True,
            'exact_relocated_xml_match': True,
            'workspace_canonical_sha256': canonical(workspace),
            'passive_canonical_sha256': canonical(passive)}


def verify_saved_static(model_xml, identity, workspace, passive, platform):
    """Recompute portable XML and static identity from preserved pre-action data.

    Native asset bytes were checked by the recorded live gate.  The saved XML is
    independently re-normalized against the original exact source-model hash.
    """
    xml = Path(model_xml).read_text()
    require(identity['schema'] == 'dml-policy-refinement-platform-use-v1', 'Platform-use schema')
    require(identity['platform_receipt_sha256'] == platform['_receipt_sha256'], 'Platform receipt identity')
    require(identity['current_xml_sha256'] == hashlib.sha256(xml.encode()).hexdigest(),
            'Saved native model XML changed')
    require(identity['original_model_xml_sha256'] == platform['original_model_xml_sha256'],
            'Original native model identity changed')
    assets = platform['model_portability']['assets']
    require(identity['asset_count'] == len(assets)
            and identity['asset_inventory_sha256'] == canonical(assets)
            and identity['asset_hashes_verified'] is True
            and identity['exact_relocated_xml_match'] is True, 'Native asset/provenance receipt')
    _verify_xml(xml, identity['current_asset_root'], platform)
    for key, value in [('workspace', workspace), ('passive', passive)]:
        require(canonical(value) == identity[key + '_canonical_sha256']
                == platform[key + '_canonical_sha256'], 'Saved exact static metadata changed: ' + key)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = create_platform_static(args.screen, args.audit, args.bundle, args.output)
    print(json.dumps({'passed': True, 'output': str(args.output),
                      'node_audit_sha256': result['node_audit_sha256'],
                      'original_model_xml_sha256': result['original_model_xml_sha256']}))


if __name__ == '__main__':
    main()
