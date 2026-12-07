#!/usr/bin/env python3
"""Verify the original geometry input bundle using Python standard library only."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, default=Path('.'), help='Directory containing runs/')
a = p.parse_args()
bundle = a.root / 'runs/geometry-fresh-2026-11-01-inputs'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
expected = '2bda16343348deca3e5be3b156541ef73a49f410231a2a8653062a3316151049'
if sha(bundle / 'manifest.json') != expected:
    raise SystemExit('FAIL: original manifest hash differs')
manifest = json.loads((bundle / 'manifest.json').read_text())
actual = {str(x.relative_to(bundle)) for x in bundle.rglob('*') if x.is_file()}
if actual != set(manifest['files']) | {'manifest.json'}:
    raise SystemExit('FAIL: missing or extra bundle files')
for name, digest in manifest['files'].items():
    if sha(bundle / name) != digest:
        raise SystemExit('FAIL: file hash differs: ' + name)
print('PASS: original manifest and all 12 payload hashes match; 13 files total.')
