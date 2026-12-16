"""Local synthetic data pipeline. All writes are under the configured workspace."""
import base64
import gc
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import traceback
import unicodedata
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import requests
from .runtime import ModelManager, headers
from .reproducibility import ExperimentConfig

class _TeeOutput:
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile
    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)
    def flush(self):
        self.stream.flush()
        self.logfile.flush()
    def isatty(self):
        return self.stream.isatty()
    @property
    def encoding(self):
        return getattr(self.stream, 'encoding', 'utf-8')


def log(message):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {message}', flush=True)


def progress(items, stage, total):
    """Report completed items, elapsed time and rate without logging every image."""
    started = last = time.monotonic()
    log(f'[{stage}] Started: {total}')
    for i, item in enumerate(items, 1):
        yield item
        now = time.monotonic()
        if i == 1 or i == total or i % 10 == 0 or now - last >= 30:
            elapsed = now - started
            log(f'[{stage}] {i}/{total} | {elapsed:.1f} s | {elapsed / i:.2f} s/item | ETA {elapsed / i * (total-i):.0f} s')
            last = now


def log_output(fn):
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        logdir = self.work / 'logs'
        logdir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        kind = str(args[0]) if args and isinstance(args[0], str) else str(kwargs.get('kind', fn.__name__))
        path = logdir / f'{timestamp}_{kind}.log'
        log(f'[log] {path}')
        started = time.monotonic()
        with path.open('a', encoding='utf-8', buffering=1) as logfile:
            logfile.write(f'Started: {datetime.now().isoformat(timespec="seconds")} | {fn.__name__} | {kind}\n')
            with redirect_stdout(_TeeOutput(sys.stdout, logfile)), redirect_stderr(_TeeOutput(sys.stderr, logfile)):
                try:
                    result = fn(self, *args, **kwargs)
                    log(f'[log] Finished: {datetime.now().isoformat(timespec="seconds")} | {time.monotonic()-started:.1f} s')
                    return result
                except BaseException as exc:
                    status = 'Stopped by user' if isinstance(exc, KeyboardInterrupt) else 'Error'
                    log(f'[log] {status}: {type(exc).__name__}: {exc} | {time.monotonic()-started:.1f} s')
                    traceback.print_exc(file=logfile)
                    logfile.flush()
                    raise
    return wrapper


class CorruptSamImage(Exception):
    pass

CLASSES = ['cat', 'dog']
FILES = {'amazon':'amazon_cells_labelled.txt','imdb':'imdb_labelled.txt','yelp':'yelp_labelled.txt'}

def display_reason(reason):
    return {
        'arbiter': 'validator',
        'arbiter_reject': 'validator_reject',
        'arbiter_invalid': 'validator_invalid',
    }.get(reason, reason)


def normalize(text):
    s = unicodedata.normalize('NFC', text).casefold()
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in s).split())

def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def release():
    gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def checked(r):
    r.raise_for_status()
    return r

def parse_json(s):
    s = s.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s, flags=re.I)
    return json.loads(s)

AGREEMENT_METHOD = 'sam_yoloe_agreement'


def semantic_mask(species, a, b=None):
    """Binary foreground masks -> 0 background, 1 cat, 2 dog, 255 disagreement."""
    if species not in (1, 2):
        raise ValueError(f'Unknown species: {species}')
    a = np.asarray(a, dtype=bool)
    if b is None:
        return a.astype(np.uint8) * species
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f'Mask shape mismatch: {a.shape} != {b.shape}')
    return np.where(a == b, a.astype(np.uint8) * species, 255).astype(np.uint8)


def mask_iou(a, b):
    if a is None or b is None:
        return None
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


def mask_metadata(mask, species, method):
    return dict(mask_method=method,
                foreground_fraction=float(np.mean(mask == species)),
                ignore_fraction=float(np.mean(mask == 255)))


def save_semantic_mask(path, mask, species):
    if mask.ndim != 2 or not np.isin(mask, [0, species, 255]).all():
        raise ValueError('Invalid semantic mask')
    if not np.any(mask == species):
        raise ValueError('Semantic mask has no foreground')
    path = Path(path)
    tmp = path.with_suffix('.png.tmp')
    Image.fromarray(mask.astype(np.uint8)).save(tmp, format='PNG')
    tmp.replace(path)


class PipelineCore:
    def __init__(self, cfg, *, segmentation_only=False, kinds=('text', 'image')):
        self.c = cfg; self.root = Path(cfg['repo']).resolve(); self.work = Path(cfg['workspace']).expanduser().resolve()
        self.kinds = ('image',) if segmentation_only else tuple(kinds)
        self.segmentation_only = segmentation_only
        self.work.mkdir(parents=True, exist_ok=True)
        for p in ['records/text','records/image','images','masks','candidates','cache','preflight']:
            (self.work/p).mkdir(parents=True, exist_ok=True)
        self.cache = Path(cfg.get('cache_dir',self.work/'cache')).resolve()
        self.cache.mkdir(parents=True,exist_ok=True)
        os.environ['HF_HOME'] = str(self.cache/'huggingface')
        os.environ['TORCH_HOME'] = str(self.cache/'torch')
        self.models = ModelManager(cfg)
        self.status = {}
        self.experiment = ExperimentConfig(self)
        if segmentation_only:
            return  # Repair uses existing image records, not the source datasets.
        if 'text' in self.kinds:
            self.reviews = pd.read_csv(self.root/'data/processed/sentiment_splits.csv', keep_default_na=False)
            assert {'id','source','text','label','split'} <= set(self.reviews)
            assert set(self.reviews.label) == {0,1}
            self.rt = self.reviews.query("split == 'train'").copy()
            assert len(self.rt)
            self.raw_reviews = []
            for name, f in FILES.items():
                lines = (self.root/'data/raw/sentiment/sentiment labelled sentences'/f).read_text(encoding='utf-8').split('\n')
                self.raw_reviews.extend(line.rsplit('\t',1)[0] for line in lines if line.strip() and '\t' in line)
            assert self.raw_reviews
            self.original_text_rows = len(self.raw_reviews)
        if 'image' in self.kinds:
            self.pets = pd.read_csv(self.root/'data/processed/pets_splits.csv')
            assert {'id','species','breed','width','height','split','image_path','mask_path'} <= set(self.pets)
            self.pt = self.pets.query("split == 'train'").copy()
            assert len(self.pt)
            self.raw_images = sorted((self.root/'data/raw/images').glob('*.jpg'))
            assert self.raw_images

    def records(self, kind):
        return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((self.work/'records'/kind).glob('*.json'))]

    def save(self, kind, r): atomic_json(self.work/'records'/kind/(r['id']+'.json'), r)

    def llm(self, role, prompt, seed, image=None):
        """Keep the complete text request/response protocol required by the coursework."""
        started = time.monotonic()
        conf = self.c[role]
        record = dict(timestamp=datetime.now(timezone.utc).isoformat(), role=role,
                      engine=conf.get('engine'), model=conf.get('model'), revision=conf.get('revision'),
                      seed=seed, prompt=prompt, has_image=image is not None,
                      sampling=conf.get('extra', {}), max_tokens=conf.get('max_tokens'))
        try:
            answer = self._llm(role, prompt, seed, image)
            record['response'] = answer
            return answer
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            record['elapsed_seconds'] = time.monotonic() - started
            logdir = self.work / 'logs'
            logdir.mkdir(parents=True, exist_ok=True)
            name = 'llm_text.jsonl' if image is None else 'llm_vision.jsonl'
            with (logdir / name).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _llm(self, role, prompt, seed, image=None):
        conf=self.c[role]; content=prompt
        if self.models.active != role:
            raise RuntimeError(f'{role} must run inside a managed stage')
        if conf.get('engine') == 'hf':
            if image is not None:
                raise ValueError('The hf backend supports text only; use a vision server for images.')
            return self.models.generate_hf(role, prompt, seed)
        if conf.get('engine', 'ollama' if role == 'generator' else 'rustingstrata') == 'ollama':
            if image is not None:
                b=io.BytesIO(); image.save(b, format='PNG')
                content=prompt
                images=[base64.b64encode(b.getvalue()).decode()]
            else: images=None
            options = {'temperature': 0.8, 'seed': seed, 'num_predict': 2048}
            options.update(conf.get('extra', {}))
            payload = {'model': conf['model'], 'messages': [{'role': 'user', 'content': content, **({'images': images} if images else {})}],
                       'stream': False, 'keep_alive': conf.get('keep_alive', '10m'), 'options': options}
            r = checked(requests.post(conf['url'].rstrip('/').removesuffix('/v1')+'/api/chat', json=payload,
                                      headers=headers(conf), timeout=self.c['timeout'])).json()
            return r['message']['content']
        if image is not None:
            b=io.BytesIO(); image.save(b, format='PNG'); url='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
            content=[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':url}}]
        payload={'model':conf['model'],'messages':[{'role':'user','content':content}], 'temperature':0, 'max_tokens':conf.get('max_tokens',2048),'stream':False,'seed':seed}
        payload.update(conf.get('extra',{}))
        r=checked(requests.post(conf['url'].rstrip('/').removesuffix('/v1')+'/v1/chat/completions',json=payload,headers=headers(conf),timeout=self.c['timeout'])).json()
        return r['choices'][0]['message']['content']


    def resolve_validator(self):
        engine=self.c['validator'].get('engine', 'rustingstrata')
        if engine == 'hf':
            self.models.resolve_role('validator')
            return
        data=self.models.request('validator', 'GET', '/api/tags' if engine == 'ollama' else '/v1/models').json()
        ids = [m.get('name', m.get('model')) for m in data['models']] if engine == 'ollama' else [m['id'] for m in data['data']]
        if self.c['validator']['model'] is None and len(ids)==1: self.c['validator']['model']=ids[0]
        if self.c['validator']['model'] not in ids: raise RuntimeError(f'Set VALIDATOR_MODEL; available: {ids}')

    @log_output
    def preflight(self, kinds=None):
        kinds = self.kinds if kinds is None else tuple(kinds)
        if not set(kinds) <= set(self.kinds):
            raise ValueError(f'Unsupported modalities: {kinds}')
        import shutil, importlib.metadata
        import torch
        report=[]
        def check(name,fn):
            started=time.monotonic()
            try: detail=fn(); report.append({'check':name,'ok':True,'detail':str(detail or 'OK')})
            except Exception as e: report.append({'check':name,'ok':False,'detail':f'{type(e).__name__}: {e}'})
            finally:
                result = report[-1] if report and report[-1]['check'] == name else None
                if result is not None:
                    log(f'[preflight] {name}: {"OK" if result["ok"] else "FAIL"} | {result["detail"]} | {time.monotonic()-started:.1f} s')
        for kind in kinds:
            check(f'experiment_{kind}', lambda kind=kind: self.experiment.verify(kind, commit=False))
        check('workspace',lambda: shutil.disk_usage(self.work).free//2**30)
        check('CUDA',lambda: torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only; GPU recommended')
        for name in ['resources','validator_id'] + (['generator','siebert','vader','validator_text'] if 'text' in kinds else []) + (['flux','sam','yolo','validator_vision'] if 'image' in kinds else []):
            self.status.pop(name,None)
        check('resources', lambda: self.models.prepare(kinds))
        needs_validator = ('text' in kinds and self.c['use_text_validator']) or ('image' in kinds and self.c['use_vision_validator'])
        if needs_validator: check('validator_id', self.resolve_validator)
        # A resolved model may reveal an incompatibility hidden by automatic selection.
        if needs_validator and not any(not r['ok'] for r in report if r['check'] == 'validator_id'):
            for kind in kinds:
                check(f'resolved_experiment_{kind}', lambda kind=kind: self.experiment.verify(kind, commit=False))
        if any(not r['ok'] for r in report if r['check'] in ('resources', 'validator_id')):
            self.status.update({r['check']:r['ok'] for r in report})
            atomic_json(self.work/'preflight'/('report_' + '_'.join(kinds) + '.json'), report)
            return pd.DataFrame(report)
        if 'text' in kinds: self.preflight_text_checks(check)
        if 'image' in kinds: self.preflight_image_checks(check)
        self.status.update({r['check']:r['ok'] for r in report})
        atomic_json(self.work/'preflight'/('report_' + '_'.join(kinds) + '.json'),report)
        versions={}
        for package in ['torch','transformers','ultralytics','vaderSentiment','rapidfuzz','numpy','pandas','Pillow','scipy','requests','psutil']:
            try: versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package]=None
        atomic_json(self.work/'preflight'/('versions_' + '_'.join(kinds) + '.json'),versions)
        return pd.DataFrame(report)

    def guard(self, kind):
        if kind not in self.kinds:
            raise ValueError(f'Unsupported modality: {kind}')
        if not self.models.ready:
            self.experiment.verify(kind, commit=False)
            self.models.prepare((kind,))
        needs_validator = self.c['use_text_validator' if kind == 'text' else 'use_vision_validator']
        if needs_validator and self.c['validator']['model'] is None:
            self.resolve_validator()


    def plan(self,kind):
        frame=self.rt if kind=='text' else self.pt
        group=['source','label'] if kind=='text' else ['species','breed']
        target=self.c['target_text' if kind=='text' else 'target_image']
        if target is None:
            target=max(len(self.reviews), self.original_text_rows) if kind=='text' else len(self.pets)
        elif target == 'train':
            target=len(frame)
        elif isinstance(target, int) and not isinstance(target, bool):
            target=int(target)
        else:
            raise ValueError("Target must be None, 'train', or a nonnegative integer")
        if target<0: raise ValueError('Count must be nonnegative')
        groups=list(frame.groupby(group))
        if self.c['class_distribution']=='original':
            exact=[len(x)/len(frame)*target for _,x in groups]
        elif self.c['class_distribution']=='balanced':
            if kind=='text':
                exact=[len(frame[frame.source.eq(k[0])])/len(frame)*target/len(frame[frame.source.eq(k[0])].label.unique()) for k,x in groups]
            else:
                exact=[len(x)/len(frame[frame.species.eq(k[0])])*target/frame.species.nunique() for k,x in groups]
        else: raise ValueError('CLASS_DISTRIBUTION must be original or balanced')
        counts=[int(x) for x in exact]
        for i in sorted(range(len(exact)),key=lambda i:exact[i]-counts[i],reverse=True)[:target-sum(counts)]: counts[i]+=1
        return [(tuple(x.item() if isinstance(x,np.generic) else x for x in k),n,f) for (k,f),n in zip(groups,counts) if n]


    def next_jobs(self,kind):
        existing = self.records(kind)
        accepted = Counter(tuple(r['group']) for r in existing if r['status'] == 'accepted')
        attempts = Counter(tuple(r['group']) for r in existing)
        jobs = []
        size = self.c['text_batch' if kind == 'text' else 'image_batch']
        if kind == 'image':
            age_attempts = Counter((tuple(r['group']), self.image_age(r)) for r in existing)
            plan = self.image_age_plan(existing)
        else:
            plan = [(group, target, frame, None, None) for group, target, frame in self.plan(kind)]
            pending = Counter(tuple(r['group']) for r in existing if r['status'] == 'pending')
        used_ids = {r['id'] for r in existing}
        for group,target,frame,done,reserved in plan:
            if kind == 'image':
                # Независимые лимиты попыток: неудачи со взрослыми не блокируют котят и щенков.
                filled = {age: done[age] + reserved[age] for age in target}
                ages = []
                while len(ages) < size - len(jobs):
                    available = [age for age in target if filled[age] < target[age]
                                 and age_attempts[group, age] < max(self.c['attempt_factor'] * target[age], 5)]
                    if not available: break
                    # Распределяем возрастные варианты по оставшейся генерации, а не выбираем случайно.
                    age = min(available, key=lambda a: filled[a] / target[a])
                    ages.append(age); filled[age] += 1; age_attempts[group, age] += 1
            else:
                remaining = target - accepted[group] - pending[group]
                if remaining <= 0:
                    continue
                attempt_limit = max(self.c['attempt_factor'] * target, 5)
                if attempts[group] >= attempt_limit:
                    continue
                ages = [None] * min(remaining, size - len(jobs), attempt_limit - attempts[group])
            # Используем только метаданные train, не копируем исходные тексты или изображения в промпты.
            idx = attempts[group]
            for age in ages:
                # Сохраняем схему ID и не перезаписываем сохранённые записи.
                rid=kind+'_'+digest(repr((group,idx,self.c['seed'])))[:20]
                while rid in used_ids:
                    idx += 1; rid=kind+'_'+digest(repr((group,idx,self.c['seed'])))[:20]
                used_ids.add(rid); idx += 1
                seed=int(digest(rid)[:8],16); rng=random.Random(seed)
                row=frame.iloc[rng.randrange(len(frame))]
                r={'id':rid,'group':[x.item() if isinstance(x,np.generic) else x for x in group],'seed':seed,'split':'train','status':'generated','scenario':'edge' if rng.random()<self.c['edge_fraction'] else 'typical'}
                if kind == 'text': self.build_text_job(r, group, row, rng)
                else: self.build_image_job(r, group, row, rng, age)
                jobs.append(r)
            if len(jobs)>=size: break
        return jobs


    def log_summary(self, kind, records):
        states = Counter(r['status'] for r in records)
        reasons = Counter(display_reason(r.get('reason', 'unknown'))
                          for r in records if r['status'] == 'rejected')
        log(f'[{kind}] Summary: accepted={states["accepted"]}, rejected={states["rejected"]}, pending validation={states["pending"]}, in progress={states["generated"]}')
        if reasons: log(f'[{kind}] Rejection reasons: {dict(reasons)}')
        if kind == 'image':
            plan = self.image_age_plan(records)
            target = Counter(); done = Counter()
            for group, quota, _, accepted, reserved in plan:
                target.update(quota); done.update(accepted)
            log(f'[image] Adults {done["adult"]}/{target["adult"]} | young {done["young"]}/{target["young"]} | total {sum(done.values())}/{sum(target.values())}')
            return sum(target.values()) - sum(done.values())
        target = sum(n for _, n, _ in self.plan(kind))
        log(f'[text] Total {states["accepted"]}/{target}')
        accepted = Counter(tuple(r['group']) for r in records if r['status'] == 'accepted')
        return sum(max(0, n-accepted[g]) for g,n,_ in self.plan(kind))

    def export_manifests(self, kind):
        """Export all saved records and a separate table of accepted examples."""
        if kind not in self.kinds:
            raise ValueError(f'Unsupported modality: {kind}')
        records = self.records(kind)
        frame = pd.DataFrame(records)
        if not frame.empty:
            frame.to_csv(self.work / f'{kind}_manifest.csv', index=False)
            accepted = frame[frame['status'] == 'accepted']
        else:
            accepted = pd.DataFrame(columns=['id', 'status', 'split'])
        accepted.to_csv(self.work / f'{kind}_accepted.csv', index=False)
        return records

    @log_output
    def run(self, kind, count=None, max_batches=10000):
        self.guard(kind)
        self.c['target_'+kind]=count
        self.experiment.verify(kind, commit=True)
        log(f'[{kind}] Run started: target={count!r}, workspace={self.work}, batch limit={max_batches}')
        self.log_summary(kind, self.records(kind))
        for batch in range(max_batches):
            log(f'[{kind}] Batch #{batch+1}')
            count = (self.text_batch if kind == 'text' else self.image_batch)()
            self.log_summary(kind, self.records(kind))
            if not count:
                if kind == 'image' and self.c['use_vision_validator'] and any(r['status'] == 'pending' for r in self.records('image')):
                    self.image_batch(flush=True)
                    continue
                if kind == 'text' and self.c['use_text_validator'] and any(r['status'] == 'pending' for r in self.records('text')):
                    self.text_batch(flush=True)
                    continue
                break
        (self.text_batch if kind=='text' else self.image_batch)(flush=True)
        records = self.export_manifests(kind)
        remaining = self.log_summary(kind, records)
        if remaining: log(f'[{kind}] WARNING: {remaining} more accepted items needed to meet quotas; check attempt/batch limits and rejection reasons.')
        return Counter(r['status'] for r in records)
