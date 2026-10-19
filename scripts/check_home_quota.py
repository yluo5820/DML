"""Fail before setup if ICE's persistent result quota lacks headroom."""
import json
import subprocess

text = subprocess.check_output(['quota','-w','-p'], text=True)
rows = [line.split() for line in text.splitlines() if ':/ice/ice_home/' in line]
if len(rows) != 1 or len(rows[0]) < 4:
    raise RuntimeError('Cannot establish home quota; inspect before allocating result storage')
used, _, limit = [int(v.rstrip('*')) for v in rows[0][1:4]]
free = (limit-used)*1024
print(json.dumps({'quota_free_bytes': free, 'minimum_free_bytes': 12*1024**3}))
if limit <= 0 or free < 12*1024**3:
    raise RuntimeError('Home quota has less than 12 GiB free; preserve existing files and revise storage')
