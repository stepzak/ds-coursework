"""Package the text runner and its inputs for Colab; excludes local config/weights/results."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def build(repo, destination):
    repo = Path(repo).resolve()
    destination = Path(destination).resolve()
    paths = [repo / 'requirements.txt', repo / 'requirements-artificial.txt', repo / 'data/processed/sentiment_splits.csv']
    paths += [p for p in [repo / 'data/sources.json', repo / 'docs/artificial-text-colab.md'] if p.is_file()]
    paths += sorted((repo / 'notebooks/artificial').glob('*.py'))
    paths += sorted((repo / 'data/raw/sentiment/sentiment labelled sentences').glob('*_labelled.txt'))
    paths = [p for p in paths if p.name != 'config.py']
    if len([p for p in paths if p.suffix == '.txt' and p.name.endswith('_labelled.txt')]) != 3:
        raise ValueError('Expected the three original labelled sentiment TXT files')
    blobs = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing file or symbolic link: {path}')
        blobs[path.relative_to(repo).as_posix()] = path.read_bytes()
    manifest = {name: {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                for name, data in blobs.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in blobs.items():
            archive.writestr(name, data)
        archive.writestr('bundle_manifest.json', json.dumps(manifest, indent=2))
    temporary.replace(destination)
    return {'path': str(destination), 'files': len(manifest),
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'bytes': destination.stat().st_size}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output or repo / 'deliverables/artificial-text-colab.zip'
    print(json.dumps(build(repo, output), ensure_ascii=False, indent=2))
