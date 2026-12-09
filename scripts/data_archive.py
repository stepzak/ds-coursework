import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data_archive.json'
FOLDERS = ['data/raw/images', 'data/raw/annotations', 'data/raw/sentiment',
           'data/processed', 'label_studio/images', 'label_studio/annotations', 'reports/tables']
FILES = ['data/sources.json', 'label_studio/manifest.json',
         'label_studio/pets_tasks.json', 'label_studio/pets_tasks_full.json',
         'label_studio/sentiment_tasks.json', 'label_studio/PHOTO_ATTRIBUTION.md']
INVENTORY = 'DATASET_FILES.json'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def allowed(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        return False
    return name in FILES or any(name.startswith(folder + '/') for folder in FOLDERS)


def pack(output):
    paths = [ROOT / name for name in FILES]
    for folder in FOLDERS:
        directory = ROOT / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        paths.extend(p for p in directory.rglob('*') if p.is_file())
    paths = sorted(set(paths))
    records = []
    for path in paths:
        if path.is_symlink():
            raise ValueError(f'Symlinks are not data files: {path}')
        records.append({'path': path.relative_to(ROOT).as_posix(),
                        'bytes': path.stat().st_size, 'sha256': sha256(path)})
    payload = (json.dumps(records, ensure_ascii=False, indent=2) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.part')
    with tarfile.open(temporary, 'w:gz', compresslevel=3) as archive:
        info = tarfile.TarInfo(INVENTORY)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        for path, record in zip(paths, records):
            archive.add(path, arcname=record['path'], recursive=False)
    temporary.replace(output)
    metadata = {'filename': output.name, 'format': 'tar.gz', 'sha256': sha256(output),
                'bytes': output.stat().st_size, 'files': len(records),
                'unpacked_bytes': sum(r['bytes'] for r in records),
                'download_url': None, 'folders': FOLDERS, 'files_at_root': FILES}
    META.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


def verify(path):
    metadata = json.loads(META.read_text())
    if path.stat().st_size != metadata['bytes'] or sha256(path) != metadata['sha256']:
        raise ValueError('Archive size/SHA-256 differs from data_archive.json')
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(set(names)) != len(names) or names.count(INVENTORY) != 1:
            raise ValueError('Duplicate archive entries or missing inventory')
        inventory_member = archive.getmember(INVENTORY)
        if not inventory_member.isfile():
            raise ValueError('Invalid inventory member')
        with archive.extractfile(inventory_member) as stream:
            records = json.load(stream)
        indexed = {r['path']: r for r in records}
        if len(indexed) != len(records) or len(records) != metadata['files']:
            raise ValueError('Invalid inventory size')
        if set(indexed) != set(names) - {INVENTORY}:
            raise ValueError('Archive members differ from inventory')
        for member in members:
            if member.name == INVENTORY:
                continue
            if not member.isfile() or not allowed(member.name):
                raise ValueError(f'Unsafe archive member: {member.name}')
            record = indexed[member.name]
            with archive.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if member.size != record['bytes'] or digest != record['sha256']:
                raise ValueError(f'Corrupt member: {member.name}')
    print(f'Verified {len(records)} data files and archive SHA-256.', flush=True)


def restore(path, destination):
    verify(path)
    destination = destination.resolve()
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if member.name == INVENTORY:
                continue
            target = destination / member.name
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'Unsafe destination: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    print(f'Data restored to {destination}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--output', type=Path, required=True)
    for command in ['verify', 'restore']:
        p = sub.add_parser(command)
        p.add_argument('archive', type=Path)
        if command == 'restore':
            p.add_argument('--destination', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.command == 'pack':
        pack(args.output.resolve())
    elif args.command == 'verify':
        verify(args.archive)
    else:
        restore(args.archive, args.destination)


if __name__ == '__main__':
    main()
