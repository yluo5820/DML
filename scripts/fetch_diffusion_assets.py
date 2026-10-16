"""Fetch pinned public assets; range-read just the Can member of a large ZIP."""
import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import requests


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url, self.session, self.position = url, requests.Session(), 0
        response = self.session.head(url, timeout=30)
        response.raise_for_status()
        self.size = int(response.headers['Content-Length'])

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        count = min(count if count >= 0 else self.size-self.position, self.size-self.position)
        if not count:
            return b''
        response = self.session.get(self.url, headers={'Range': f'bytes={self.position}-{self.position+count-1}'}, timeout=120)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != count:
            raise RuntimeError('Dataset server did not honor exact byte range; refusing full archive download')
        self.position += count
        return response.content


def verified(path, record):
    return (path.is_file() and path.stat().st_size == record['bytes']
            and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'])


def source(record):
    path = Path(record['path'])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', record['url'], str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', record['revision']], check=True)
    actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != record['revision']:
        raise RuntimeError(f'Existing source {path} has a different revision; preserve it and use a fresh directory')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baselines', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path('configs/diffusion_assets.json').read_text())
    source(config['policy_source'])
    if args.baselines:
        for record in config['baseline_sources']:
            source(record)
    for kind in ['checkpoint', 'dataset']:
        record = config[kind]
        path = Path(record['path'])
        if verified(path, record):
            print(f'Verified {path}')
            continue
        if path.exists():
            raise RuntimeError(f'Existing asset {path} failed checksum; refusing to overwrite it')
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == 'dataset':
            with zipfile.ZipFile(RemoteZip(record['archive_url'])) as archive:
                data = archive.read(record['member'])
        else:
            response = requests.get(record['url'], timeout=120)
            response.raise_for_status()
            data = response.content
        temporary = path.with_suffix(path.suffix+'.part')
        temporary.write_bytes(data)
        if not verified(temporary, record):
            raise RuntimeError(f'Download checksum mismatch: {temporary}')
        temporary.replace(path)
        print(f'Downloaded and verified {path}')


if __name__ == '__main__':
    main()
