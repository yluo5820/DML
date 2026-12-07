"""Audit-only repair for the archived PyTorch 2.11 CUDA transformer fast path.

The producer, frozen source files, recorded choices and tolerances are untouched.
Only the independent transformer's FFN activation changes from erf to the tanh
GELU used by CUDA _addmm_activation. The FIERCE adapter keeps ordinary erf GELU.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np


def cuda_fused_gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def install_cuda_transformer_reference(module):
    """Reuse all frozen NumPy equations, with a separate FFN activation binding."""
    original = module.causal_head
    namespace = dict(original.__globals__)
    namespace['gelu'] = cuda_fused_gelu
    replacement = types.FunctionType(original.__code__, namespace,
                                     original.__name__, original.__defaults__,
                                     original.__closure__)
    module.causal_head = replacement
    # fierce_risk resolves causal_head from its original module, but its adapter
    # still resolves the original erf-based module.gelu. No global GELU patch.
    return original


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'bundle', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run, bundle, report = (p.resolve() for p in (args.run, args.bundle, args.report))
    base_report = report.with_name(report.stem + '.frozen-checks.json')
    if report.exists() or base_report.exists():
        raise FileExistsError('Preserve prior audit reports')
    sys.path[:0] = [str(bundle / 'source/scripts'), str(bundle / 'source/src')]
    import audit_policy_refinement_pilot as audit
    import dml_pilot.paper_baselines.numpy_visual_heads as heads

    lock = json.loads((run / 'run-lock.json').read_text())
    packages = (run / 'receipts/packages.txt').read_text().splitlines()
    backbone = json.loads((run / 'receipts/backbone.json').read_text())
    if 'torch==2.11.0+cu128' not in packages or backbone['cuda_device'] != 'NVIDIA L40S':
        raise ValueError('Repair is restricted to the diagnosed archived CUDA runtime')
    if lock['dml_revision'] != '8d005843db0925ff54c25e8fca4550c6b1a4a5bb':
        raise ValueError('Unexpected frozen producer revision')
    for name in ('scripts/audit_policy_refinement_pilot.py',
                 'src/dml_pilot/paper_baselines/numpy_visual_heads.py',
                 'src/dml_pilot/paper_baselines/foresight.py',
                 'src/dml_pilot/paper_baselines/fierce_adaptation.py',
                 'scripts/policy_refinement_scoring.py'):
        expected = lock['source_hashes'].get(name) or lock['staging_asset_hashes']['source/' + name]
        if sha(bundle / 'source' / name) != expected:
            raise ValueError('Frozen implementation identity: ' + name)
    if (audit.HEAD_ATOL, audit.HEAD_RTOL) != (5e-5, 2e-5):
        raise ValueError('Original head tolerances required')
    if Path(audit.__file__).resolve() != bundle / 'source/scripts/audit_policy_refinement_pilot.py':
        raise ValueError('Auditor must come from the preserved source archive')
    original = install_cuda_transformer_reference(heads)
    print('Beginning all frozen checks with explicit CUDA FFN GELU reference', flush=True)
    try:
        result = audit.verify(run, bundle, base_report)
    finally:
        heads.causal_head = original
    result['audit_repair'] = {
        'kind': 'independent_reference_backend_activation_correction',
        'producer_and_recorded_artifacts_modified': False,
        'original_failed_job': 7595720,
        'frozen_checks_report_sha256': sha(base_report),
        'wrapper_sha256': sha(__file__),
        'wrapper_source': Path(__file__).read_text(),
        'recorded_packages_sha256': sha(run / 'receipts/packages.txt'),
        'transformer_ffn_gelu': 'tanh approximation used by CUDA fused addmm activation',
        'fierce_adapter_gelu': 'original erf GELU, unchanged',
        'head_atol': audit.HEAD_ATOL, 'head_rtol': audit.HEAD_RTOL,
        'other_checks_changed': False,
        'upstream_sources': [
            'https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/transformer.cpp',
            'https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Blas.cpp'],
        'completed_utc': datetime.now(timezone.utc).isoformat(),
    }
    with report.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'passed': True, 'report': str(report),
                      'report_sha256': sha(report), 'scientific_verification_complete': True}), flush=True)


if __name__ == '__main__':
    main()
