"""Verify the small transferred input bundle, before creating fitted models."""
import hashlib
import json
from pathlib import Path
import subprocess

manifest = json.loads(Path('configs/ice_input_manifest.json').read_text())
for name, expected in manifest['files'].items():
    path = Path(name)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'Input checksum mismatch: {path}')
for name, revision in manifest['sources'].items():
    actual = subprocess.check_output(['git','-C',name,'rev-parse','HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git','-C',name,'status','--porcelain','--untracked-files=no'],text=True)
    if actual != revision or dirty:
        raise RuntimeError(f'Pinned source mismatch: {name}')
print(f"Verified {len(manifest['files'])} input files and {len(manifest['sources'])} source revisions")
