"""Validate completed feature files from a preserved, time-limited attempt."""
from pathlib import Path
import hashlib
import json
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def completed_prefix(log, expected):
    """A logged completion follows file closure; an unlogged tail is not reused."""
    ids=[]
    for line in Path(log).read_text().splitlines():
        if not line.startswith('{'):continue
        row=json.loads(line)
        if row.get('stage')=='readout_features':
            ids.append(row['source'])
            if row['completed']!=len(ids):raise ValueError('Nonsequential feature completion log')
    if ids!=list(expected)[:len(ids)]:raise ValueError('Completed sources are not the allocated prefix')
    return ids


def validate_feature(path, *, observed, progress, slots, nominal):
    with np.load(path,allow_pickle=False) as f:
        required={'predicted','observed','remaining','progress','slots','nominal'}
        if set(f.files)!=required:raise ValueError('Wrong feature fields')
        if f['predicted'].shape!=(len(slots),26,1408) or f['observed'].shape!=(21,1408):
            raise ValueError('Wrong feature shape')
        if any(not np.isfinite(f[k]).all() for k in required):raise ValueError('Nonfinite preserved feature')
        np.testing.assert_array_equal(f['slots'],slots)
        assert f['nominal'].shape==() and int(f['nominal'])==nominal
        np.testing.assert_array_equal(f['progress'],progress)
        # Independent CPU pooling versus the original float32 MPS reduction.
        np.testing.assert_allclose(f['observed'],np.asarray(observed,dtype=np.float64).mean(1),atol=5e-5,rtol=2e-5)
        expected_remaining=(400-np.arange(41,67,dtype=np.float32))/400
        np.testing.assert_allclose(f['remaining'],expected_remaining,atol=1e-7,rtol=0)
        np.testing.assert_array_equal(f['predicted'][:,:20],np.repeat(f['predicted'][:1,:20],len(slots),axis=0))
    return sha(path)
