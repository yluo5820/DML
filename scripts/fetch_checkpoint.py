"""Download the official small checkpoint and verify its recorded checksum."""
import hashlib
import json
from pathlib import Path
import urllib.request

root = Path(__file__).resolve().parents[1]
spec = json.loads((root / "configs/checkpoint.json").read_text())
target = root / spec["local_path"]
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest() != spec["sha256"]:
        raise SystemExit("Existing checkpoint differs; inspect it before replacing it.")
else:
    temp = target.with_suffix(".download")
    try:
        with urllib.request.urlopen(spec["url"], timeout=60) as response, temp.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != spec["sha256"]:
            raise SystemExit("Downloaded checkpoint checksum mismatch")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
print(f"Verified checkpoint: {target}")
