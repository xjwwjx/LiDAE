"""Verify the public LiDAE packages with Python 3 (standard library)."""
import csv
import hashlib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def checksums(text):
    return {name: h for h, name in (row.split('  ', 1) for row in text.splitlines())}


def main():
    archives = checksums((root / 'SHA256SUMS.txt').read_text())
    if len(archives) != 10:
        raise ValueError('Expected ten ZIP files')
    verified = {}
    for name, expected in archives.items():
        path = root / name
        with path.open('rb') as stream:
            if digest(stream) != expected:
                raise ValueError(name)
        with zipfile.ZipFile(path) as z:
            members = checksums(z.read('SHA256SUMS.txt').decode())
            if set(z.namelist()) != set(members) | {'SHA256SUMS.txt'}:
                raise ValueError('Unexpected files in ' + name)
            for member, sha in members.items():
                with z.open(member) as stream:
                    if digest(stream) != sha:
                        raise ValueError(member)
                verified[name, member] = sha
        print('OK', name)
    with (root / 'checkpoints.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    expected_names = {f'{det}_{method}_s{i}.pth' for det in ['fcos','atss','gfl','vfnet']
                      for method in ['Baseline','LiDAE'] for i in range(3)}
    if len(rows) != 24 or {r['file'] for r in rows} != expected_names:
        raise ValueError('Incomplete checkpoint list')
    for row in rows:
        if verified[row['archive'], row['file']] != row['state_dict_sha256']:
            raise ValueError(row['file'])
    print('Verified 24 detector checkpoints, initialization and annotations.')


if __name__ == '__main__':
    main()
