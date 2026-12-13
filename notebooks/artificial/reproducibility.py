"""Per-modality experiment provenance and resume guard; never overwrites legacy config.json."""
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path


# Settings that can change the produced examples, labels or duplicate decisions.
COMMON = ('seed', 'class_distribution', 'edge_fraction', 'check_duplicates')
FIELDS = {
    'image': COMMON + ('image_width', 'image_height', 'image_steps', 'image_cfg', 'sam',
        'sam_conf', 'sam_refine_iterations', 'yolo_conf', 'iou_threshold', 'min_foreground',
        'max_foreground', 'phash_distance', 'young_animal_fraction', 'use_vision_validator'),
    'text': COMMON + ('text_prompt_version', 'siebert', 'siebert_revision', 'siebert_threshold', 'vader_threshold', 'fuzzy_threshold',
        'fuzzy_min_chars', 'use_text_validator'),
}


def canonical(value):
    return json.loads(json.dumps(value, default=str, sort_keys=True))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def role_identity(conf):
    # Endpoint/port, timeout and keep-alive are operational; model, engine and sampling are not.
    return {k: conf.get(k) for k in ('engine', 'model', 'revision', 'device', 'dtype',
                                   'max_input_tokens', 'extra', 'max_tokens')}


def signature(cfg, kind):
    out = {k: cfg[k] for k in FIELDS[kind] if k in cfg}
    if kind == 'image':
        out['flux'] = {k: cfg['flux'].get(k) for k in ('fields', 'output_node')}
        if cfg.get('use_vision_validator'):
            out['validator'] = role_identity(cfg['validator'])
    else:
        out['generator'] = role_identity(cfg['generator'])
        if cfg.get('use_text_validator'):
            out['validator'] = role_identity(cfg['validator'])
    return canonical(out)


def differences(old, new, prefix='', *, legacy=False, provisional=False):
    result = []
    for key in sorted(old if legacy else old.keys() | new.keys()):
        name = f'{prefix}.{key}' if prefix else key
        a, b = old.get(key), new.get(key)
        # Older local runs used this same prompt before it had a version field.
        if key == 'text_prompt_version' and key not in old and b == 'conditional-original-v1':
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            result.extend(differences(a, b, name, legacy=legacy, provisional=provisional))
        elif key in ('model', 'revision', 'siebert_revision') and ((provisional and b is None) or (legacy and a is None)):
            # Automatic selection is checked again after /models resolves the actual ID.
            continue
        elif a != b:
            result.append(f'{name}: {a!r} -> {b!r}')
    return result


class ExperimentConfig:
    def __init__(self, pipe):
        self.pipe = pipe
        self.folder = pipe.work / 'experiments'
        self.legacy = read_json(pipe.work / 'config.json')
        self.file_cache = {}
        if not pipe.segmentation_only and pipe.c['seed'] is None:
            previous = next((read_json(self.folder / kind / 'baseline.json') for kind in pipe.kinds
                             if (self.folder / kind / 'baseline.json').exists()), None)
            if previous is not None:
                pipe.c['seed'] = previous['settings']['seed']
            elif self.legacy is not None and self.legacy.get('seed') is not None:
                pipe.c['seed'] = self.legacy['seed']
            else:
                pipe.c['seed'] = random.SystemRandom().randrange(2**32)

    def sha(self, path):
        path = Path(path).resolve()
        st = path.stat()
        stamp = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if path not in self.file_cache or self.file_cache[path][0] != stamp:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            self.file_cache[path] = (stamp, h.hexdigest())
        return self.file_cache[path][1]

    def input_hashes(self, kind):
        root = self.pipe.root
        if kind == 'image':
            paths = [root/'data/processed/pets_splits.csv'] + sorted((root/'data/raw/images').glob('*.jpg'))
            # The train example's mask is an input to the vision preflight.
            paths += [root / self.pipe.pt.iloc[0].image_path, root / self.pipe.pt.iloc[0].mask_path]
        else:
            paths = [root/'data/processed/sentiment_splits.csv'] + sorted(
                (root/'data/raw/sentiment/sentiment labelled sentences').glob('*_labelled.txt'))
        entries = [(p.relative_to(root).as_posix(), self.sha(p)) for p in sorted(set(paths))]
        return {'files': len(entries), 'sha256': hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}

    def model_hashes(self, kind, repair=False):
        if kind != 'image':
            return {}
        cfg = self.pipe.c
        # Remote SAM/FLUX/LLM weights are identified by their configured names;
        # the workflow is hashed and local YOLO weights are hashed byte-for-byte.
        paths = {'yolo_weights': cfg['yolo']}
        if not repair:
            paths['flux_workflow'] = cfg['flux']['workflow']
        return {key: self.sha(path) for key, path in paths.items()}

    def verify(self, kind, *, commit, repair=False):
        cfg = self.pipe.c
        phase = 'image_repair' if repair else kind
        path = self.folder / phase / 'baseline.json'
        baseline = read_json(path)
        settings = signature(cfg, kind)
        if repair:
            # A repair is intentionally separate from generation; FLUX is not used.
            settings = {k:v for k,v in settings.items() if k in ('sam','sam_conf','sam_refine_iterations',
                'yolo_conf','iou_threshold','min_foreground','max_foreground','use_vision_validator','validator')}
        hashes = {'models': self.model_hashes(kind, repair)}
        if not repair:
            hashes['source_data'] = self.input_hashes(kind)
        candidate = {'settings': settings, 'hashes': hashes}
        legacy = not repair and baseline is None and bool(self.pipe.records(kind))
        if baseline is not None:
            changes = differences(baseline['settings'], settings, provisional=not commit)
            changes += differences(baseline['hashes'], hashes, 'hashes')
        elif legacy and self.legacy is not None:
            changes = differences(signature(self.legacy, kind), settings, legacy=True, provisional=not commit)
        else:
            changes = []
        if changes:
            raise RuntimeError(f'Incompatible {phase} experiment in {self.pipe.work}. '
                'Use the original settings or a separate workspace; existing metadata was not overwritten.\n  ' + '\n  '.join(changes))
        if not commit:
            return
        if baseline is None:
            candidate['created_at'] = datetime.now(timezone.utc).isoformat()
            candidate['legacy_unverified'] = legacy
            if legacy:
                print(f'[config] WARNING: {kind} legacy records have no historical input/model hashes; '
                      'current hashes establish a baseline, not proof of historical provenance.', flush=True)
            write_json(path, candidate)
        # Operational settings may change (batch size, target, endpoint, etc.). Keep each version.
        snapshot = {'config': canonical(cfg), 'settings': settings, 'hashes': hashes}
        # API credentials are supplied via environment variables, not persisted in config.
        key = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[:20]
        snapshot_path = path.parent / 'history' / (key + '.json')
        if not snapshot_path.exists():
            snapshot['recorded_at'] = datetime.now(timezone.utc).isoformat()
            write_json(snapshot_path, snapshot)
