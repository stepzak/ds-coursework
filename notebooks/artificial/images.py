"""Synthetic images: modality-specific stages."""
from collections import Counter
import hashlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import requests
from scipy.fft import dctn

from .common import (AGREEMENT_METHOD, CLASSES, CorruptSamImage, PipelineCore,
                     atomic_json, checked, log, mask_iou, mask_metadata,
                     parse_json, progress, release, save_semantic_mask,
                     semantic_mask)
from .runtime import managed

class ImagesMixin:
    def flux(self, prompt, seed, width, height):
        conf=self.c['flux']; w=max(64,round(width/16)*16); h=max(64,round(height/16)*16)
        graph=json.loads(Path(conf['workflow']).read_text(encoding='utf-8'))
        candidates={
            'prompt': ('text','prompt'), 'seed': ('seed','noise_seed'),
            'width': ('width',), 'height': ('height',), 'steps': ('steps',),
            'cfg': ('cfg','guidance'),
        }
        values={'prompt':prompt,'seed':seed,'width':w,'height':h,
                'steps':self.c['image_steps'],'cfg':self.c['image_cfg']}
        for k,val in values.items():
            if val is None: continue
            mapping=conf['fields'][k]
            if mapping is None:
                matches=[(node,field) for node,data in graph.items() for field,v in data.get('inputs',{}).items()
                         if field in candidates[k] and (isinstance(v,str) if k=='prompt' else isinstance(v,(int,float)) and not isinstance(v,bool))]
                if len(matches)!=1:
                    raise ValueError(f'COMFY_{k.upper()}: specify (node ID, input name); candidates: {matches}')
                mapping=matches[0]
            node,field=mapping
            if field not in graph[str(node)]['inputs']: raise ValueError(f'Invalid workflow input: {mapping}')
            graph[str(node)]['inputs'][field]=val
        output_node=conf['output_node']
        if output_node is None:
            matches=[node for node,data in graph.items() if data.get('class_type') in ('SaveImage','PreviewImage')]
            if len(matches)!=1: raise ValueError(f'Specify COMFY_OUTPUT_NODE; candidates: {matches}')
            output_node=matches[0]
        url=conf['url'].rstrip('/')
        pid=checked(requests.post(url+'/prompt',json={'prompt':graph},timeout=30)).json()['prompt_id']
        submitted = last_wait = time.monotonic()
        deadline=submitted+self.c['timeout']
        while time.monotonic()<deadline:
            now = time.monotonic()
            if now-last_wait >= 30:
                log(f'[FLUX] Waiting for ComfyUI: {now-submitted:.0f} s | prompt_id={pid}')
                last_wait = now
            rec=checked(requests.get(url+'/history/'+pid,timeout=30)).json().get(pid)
            if rec:
                if rec.get('status',{}).get('status_str')=='error': raise RuntimeError(str(rec['status']))
                outputs=rec.get('outputs',{}).get(str(output_node),{}).get('images',[])
                if outputs:
                    f=outputs[0]; im=Image.open(io.BytesIO(checked(requests.get(url+'/view',params={k:f[k] for k in ['filename','subfolder','type']},timeout=60)).content)).convert('RGB'); break
            time.sleep(1)
        else: raise TimeoutError('Comfy generation timed out')
        return im.resize((int(width),int(height)),Image.Resampling.LANCZOS)


    @managed('sam')
    def sam_batch(self, images, species, on_corrupt=None):
        url = self.c['flux']['url'].rstrip('/')
        results = []
        if len(images) != len(species): raise ValueError('Each image requires a species')
        for im, animal in progress(zip(images, species), 'SAM', len(images)):
            try:
                if animal not in (1, 2): raise ValueError(f'Unknown species: {animal}')
                buf = io.BytesIO(); im.save(buf, format='PNG'); original = buf.getvalue()
                for attempt in range(3):
                    uploaded = checked(requests.post(url+'/upload/image', files={'image': ('sam_input.png', io.BytesIO(original), 'image/png')}, data={'type':'input', 'overwrite':'false'}, timeout=60)).json()
                    stored = checked(requests.get(url+'/view', params={'filename':uploaded['name'], 'subfolder':uploaded.get('subfolder',''), 'type':'input'}, timeout=60)).content
                    if hashlib.sha256(stored).digest() == hashlib.sha256(original).digest(): break
                    print(f'[SAM] File corrupted during upload to ComfyUI, attempt {attempt+1}/3', flush=True)
                else: raise CorruptSamImage('Could not upload an uncorrupted image to ComfyUI')
                masks = []
                for cls in [CLASSES[int(animal)-1]]:
                    graph = {
                        '1': {'class_type':'CheckpointLoaderSimple', 'inputs':{'ckpt_name':self.c['sam']}},
                        '2': {'class_type':'LoadImage', 'inputs':{'image':uploaded['name']}},
                        '3': {'class_type':'CLIPTextEncode', 'inputs':{'clip':['1',1], 'text':cls}},
                        '4': {'class_type':'SAM3_Detect', 'inputs':{'model':['1',0], 'image':['2',0], 'conditioning':['3',0], 'threshold':self.c['sam_conf'], 'refine_iterations':self.c['sam_refine_iterations'], 'individual_masks':True}},
                        '5': {'class_type':'MaskToImage', 'inputs':{'mask':['4',0]}},
                        '6': {'class_type':'SaveImage', 'inputs':{'images':['5',0], 'filename_prefix':'sam_masks'}}}
                    pid = checked(requests.post(url+'/prompt', json={'prompt':graph}, timeout=30)).json()['prompt_id']
                    retries = 0
                    submitted = last_wait = time.monotonic()
                    deadline = submitted + self.c['timeout']
                    while time.monotonic() < deadline:
                        now = time.monotonic()
                        if now-last_wait >= 30:
                            log(f'[SAM] Waiting for ComfyUI: {now-submitted:.0f} s | prompt_id={pid}')
                            last_wait = now
                        rec = checked(requests.get(url+'/history/'+pid, timeout=30)).json().get(pid)
                        if rec:
                            if rec.get('status',{}).get('status_str') == 'error':
                                status = rec['status']
                                retryable = any(event[0] == 'execution_error' and event[1].get('node_type') == 'LoadImage' and event[1].get('exception_type') == 'av.error.ExternalError' for event in status.get('messages', []))
                                if retryable and retries < 2:
                                    retries += 1
                                    print(f'[SAM] ComfyUI decoding error, retry {retries}/2', flush=True)
                                    time.sleep(2)
                                    pid = checked(requests.post(url+'/prompt', json={'prompt':graph}, timeout=30)).json()['prompt_id']
                                    continue
                                if retryable: raise CorruptSamImage(str(status))
                                raise RuntimeError(str(status))
                            for f in rec.get('outputs',{}).get('6',{}).get('images',[]):
                                data = checked(requests.get(url+'/view', params={k:f[k] for k in ('filename','subfolder','type')}, timeout=60)).content
                                mask = np.asarray(Image.open(io.BytesIO(data)).convert('L')) > 127
                                if mask.any(): masks.append((CLASSES.index(cls)+1, mask))
                            break
                        time.sleep(0.2)
                    else: raise TimeoutError('ComfyUI SAM timed out')
                results.append(masks)
                self._sam_bad_streak = 0
            except CorruptSamImage as exc:
                self._sam_bad_streak = getattr(self, '_sam_bad_streak', 0) + 1
                if on_corrupt is None: raise
                on_corrupt(len(results), str(exc))
                results.append(None)
                print(f'[SAM] Corrupted image skipped; consecutive failures: {self._sam_bad_streak}/3', flush=True)
                if self._sam_bad_streak >= 3:
                    raise RuntimeError('SAM: failed to read three distinct images in a row') from exc
        return results


    @managed('yolo')
    def yolo_batch(self, images):
        from ultralytics import YOLOE
        import torch
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'.*torch\.jit\.load.*deprecated.*', category=FutureWarning)
            model=YOLOE(self.c['yolo']); model.set_classes(CLASSES)
        out=[]
        try:
            for im in progress(images, 'YOLOE', len(images)):
                r=model.predict(im,conf=self.c['yolo_conf'],retina_masks=True,verbose=False,device=0 if torch.cuda.is_available() else 'cpu')[0]
                out.append([] if r.masks is None else [(int(c)+1,m.detach().cpu().numpy().astype(bool)) for c,m in zip(r.boxes.cls.tolist(),r.masks.data)])
            return out
        finally: del model; release()


    def valid_mask(self, masks, species, size):
        matching=[m for c,m in (masks or []) if c == species]
        if len(matching) != 1: return None
        m=matching[0]
        for c,other in masks:
            if c == species: continue
            if other.shape != m.shape: return None
            union=np.logical_or(m,other).sum()
            if not union or np.logical_and(m,other).sum()/union < self.c['iou_threshold']: return None
        if m.shape!=(size[1],size[0]): m=np.asarray(Image.fromarray(m.astype('uint8')).resize(size,Image.Resampling.NEAREST),dtype=bool)
        return m if self.c['min_foreground']<=m.mean()<=self.c['max_foreground'] else None


    def agreement_mask(self, species, a, b):
        if a is None or b is None:
            return None
        mask = semantic_mask(species, a, b)
        foreground = np.mean(mask == species)
        return mask if self.c['min_foreground'] <= foreground <= self.c['max_foreground'] else None


    def segmentation_decision(self, species, a, b):
        """Only review disagreements with at least one valid candidate."""
        iou = mask_iou(a, b)
        if a is None and b is None:
            return 'no_valid_masks', None, iou
        if a is None or b is None:
            return 'missing_valid_mask', None, iou
        merged = self.agreement_mask(species, a, b)
        if merged is not None and iou is not None and iou >= self.c['iou_threshold']:
            return 'agreement', merged, iou
        return 'mask_disagreement', None, iou


    def save_review_masks(self, r, masks, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for name, mask in zip(('a', 'b'), masks):
            path = directory / (r['id'] + '_' + name + '.png')
            if mask is None:
                path.unlink(missing_ok=True)
            else:
                tmp = path.with_suffix('.png.tmp')
                Image.fromarray(mask.astype(np.uint8)*255).save(tmp, format='PNG')
                tmp.replace(path)
        r['review_mask_available'] = [m is not None for m in masks]


    def load_review_masks(self, r, directory):
        available = r.get('review_mask_available', [True, True])
        if len(available) != 2:
            raise ValueError('Invalid review mask availability')
        masks = []
        for name, present in zip(('a', 'b'), available):
            if not present:
                masks.append(None)
                continue
            with Image.open(directory / (r['id'] + '_' + name + '.png')) as im:
                masks.append(np.asarray(im.convert('L')) > 0)
        return masks


    def arbitrate_masks(self, r, im, masks):
        if len(masks) != 2:
            raise ValueError('Expected two candidate slots')
        masks = [m if m is not None and m.shape == (im.height, im.width) and m.any()
                 and self.c['min_foreground'] <= m.mean() <= self.c['max_foreground'] else None
                 for m in masks]
        available = [name for name, m in zip(('A', 'B'), masks) if m is not None]
        if not available:
            return None, 'no_valid_masks'
        prompt = (f'Original and candidate mask overlays A and B. Is there exactly one recognizable {CLASSES[int(r["species"])-1]}? '
                  f'Available masks: {", ".join(available) or "none"}. Missing masks are not selectable. '
                  'Select an available mask only if it covers the entire animal and no background; otherwise choose reject. '
                  'Return only JSON {"choice":"A"} or B or reject.')
        try:
            answer = parse_json(self.llm('validator', prompt, r['seed'], self.overlay(im, masks)))
            r['arbiter'] = answer
            choice = answer.get('choice') if isinstance(answer, dict) else None
        except (ValueError, TypeError, KeyError):
            choice = None
        if choice == 'reject':
            return None, 'arbiter_reject'
        if choice not in available:
            return None, 'arbiter_invalid'
        return semantic_mask(int(r['species']), masks[0 if choice == 'A' else 1]), ('sam_validated' if choice == 'A' else 'yoloe_validated')


    def accept_image(self, r, im, mask, reason, method):
        species = int(r['species'])
        if mask.shape != (im.height, im.width):
            raise ValueError('Image/mask dimensions differ')
        image_path = 'images/' + r['id'] + '.png'
        mask_path = 'masks/' + r['id'] + '.png'
        im.save(self.work / image_path)
        save_semantic_mask(self.work / mask_path, mask, species)
        r.update(status='accepted', reason=reason, image_path=image_path, mask_path=mask_path,
                 **mask_metadata(mask, species, method))
        self.save('image', r)


    def vision_probe(self):
        rng=random.SystemRandom(); colors={'red':'#ed2020','blue':'#2454e8','green':'#16852e','yellow':'#e5bf00'}; shapes=['circle','triangle','square']
        cases=rng.sample([(c,s) for c in colors for s in shapes],4)
        for i,(color,shape) in enumerate(cases):
            im=Image.new('RGB',(192,192),'white'); d=ImageDraw.Draw(im); x=rng.randint(12,65); y=rng.randint(12,65)
            if shape=='circle': d.ellipse((x,y,x+90,y+90),fill=colors[color])
            elif shape=='square': d.rectangle((x,y,x+90,y+90),fill=colors[color])
            else: d.polygon([(x+45,y),(x,y+90),(x+90,y+90)],fill=colors[color])
            answer=parse_json(self.llm('validator','Identify the shape and color. Return only JSON with keys color and shape, lowercase English.',i,im))
            assert answer=={'color':color,'shape':shape}, f'Expected {color} {shape}, got {answer}'
        # Для проверки берём реальное животное из train, не из оценочных выборок.
        row=self.pt.iloc[0]; im=Image.open(self.root/row.image_path).convert('RGB')
        answer=parse_json(self.llm('validator','Is the main animal a cat or dog? Return only JSON {"species":"cat"} or {"species":"dog"}.',123,im))
        assert answer.get('species')==CLASSES[int(row.species)-1],answer
        mask=np.asarray(Image.open(self.root/row.mask_path))==int(row.species)
        assert mask.any(), 'Empty control mask'
        # Настоящая маска и пустая альтернатива: проверяем понимание наложения, а не только передачу изображений.
        a=parse_json(self.llm('validator','Three panels: original animal, A, B. Which red overlay covers the animal? Return only JSON {\"choice\":\"A\"} or B or reject.',124,self.overlay(im,[mask,None])))
        assert a.get('choice')=='A',a


    def image_hash(self, path):
        with Image.open(path) as im:
            thumb=im.convert('RGB').convert('L').resize((32,32),Image.Resampling.LANCZOS)
            coef=dctn(np.asarray(thumb,dtype=float),norm='ortho')[:8,:8].ravel(); bits=coef>np.median(coef[1:]); bits[0]=False
            ph=int.from_bytes(np.packbits(bits).tobytes(),'big')
        return hashlib.sha256(Path(path).read_bytes()).hexdigest(),ph


    def image_index(self):
        # Переиспользуем исходные хеши; сбрасываем кеш при изменении пути, размера или времени модификации.
        cache=self.cache/'original_hashes.json'; old=json.loads(cache.read_text()) if cache.exists() else {}; new={}
        for p in self.raw_images:
            stat=p.stat(); stamp=[stat.st_size,stat.st_mtime_ns]; key=str(p)
            new[key]=old[key] if key in old and old[key][:2]==stamp else stamp+list(self.image_hash(p))
        atomic_json(cache,new); pairs=[tuple(x[2:]) for x in new.values()]
        pairs.extend((r['sha256'], r['phash']) for r in self.records('image')
                     if r['status'] in ('accepted', 'pending', 'resegment_pending', 'resegment_retry')); return pairs


    def image_duplicate(self,h,idx):
        if any(h[0]==x[0] for x in idx): return 'sha256_duplicate'
        if self.c['check_duplicates'] and any((h[1]^x[1]).bit_count()<=self.c['phash_distance'] for x in idx): return 'phash_candidate'
        return None


    @staticmethod
    def image_age(record):
        # Старые записи без метаданных о возрасте не считаются подтверждёнными малышами.
        return 'young' if record.get('variation', {}).get('age') == 'young' else 'adult'


    def image_age_plan(self, existing=None):
        existing = self.records('image') if existing is None else existing
        fraction = float(self.c['young_animal_fraction'])
        if not 0 <= fraction < 1:
            raise ValueError('YOUNG_ANIMAL_FRACTION must be in [0, 1)')
        accepted = Counter((tuple(r['group']), self.image_age(r)) for r in existing if r['status'] == 'accepted')
        reserved = Counter((tuple(r['group']), self.image_age(r)) for r in existing if r['status'] in ('generated', 'pending'))
        def nearest(n): return int(n + 0.5)
        plan = []
        base_plan = self.plan('image')
        # Распределение методом наибольших остатков выделяет долю малышей даже в небольших пилотах.
        exact = [base * fraction for _, base, _ in base_plan]
        quotas = [int(n) for n in exact]
        for i in sorted(range(len(exact)), key=lambda i: exact[i] - quotas[i], reverse=True)[:nearest(sum(exact)) - sum(quotas)]:
            quotas[i] += 1
        for (group, base, frame), base_young in zip(base_plan, quotas):
            adult = accepted[group, 'adult'] + reserved[group, 'adult']
            young = accepted[group, 'young'] + reserved[group, 'young']
            # Сохраняем всех уже принятых взрослых животных. Если их квота превышена,
            # добавляем только недостающих малышей, не заменяя файлы.
            target_young = max(base_young, nearest(adult * fraction / (1 - fraction)) if adult > base - base_young else 0)
            target_adult = max(adult, base - max(target_young, young))
            target_young = max(young, target_young)
            plan.append((group, {'adult': target_adult, 'young': target_young}, frame,
                         {age: accepted[group, age] for age in ('adult', 'young')},
                         {age: reserved[group, age] for age in ('adult', 'young')}))
        return plan


    def overlay(self,im,masks):
        # Показываем оригинал и отдельно окрашенные маски-кандидаты, не подсказывая, какая лучше.
        panels=[im.copy()]; base=np.array(im)
        for m in masks:
            arr=base.copy()
            if m is not None: arr[m]=(arr[m]*.45+np.array([255,60,30])*.55).astype(np.uint8)
            panels.append(Image.fromarray(arr))
        w,h=im.size; canvas=Image.new('RGB',(3*w,h+28),'white'); d=ImageDraw.Draw(canvas)
        for i,p in enumerate(panels): canvas.paste(p,(i*w,28)); d.text((i*w+5,6),(['Original'] + [name if m is not None else name + ' (unavailable)' for name, m in zip(('A', 'B'), masks)])[i],fill='black')
        return canvas


    def requeue_image_review(self, r, missing):
        log(f'[images] Recovering {r["id"]}: missing {missing}; returning to generation/segmentation queue')
        r.update(status='generated', reason='missing_review_files')
        for key in ('review_mask_available', 'iou', 'arbiter'):
            r.pop(key, None)
        self.save('image', r)


    def pending_image_reviews(self):
        pending = []
        directory = self.work / 'candidates'
        for r in self.records('image'):
            if r['status'] != 'pending':
                continue
            available = r.get('review_mask_available', [True, True])
            if len(available) != 2:
                raise ValueError('Invalid review mask availability')
            if not any(available):
                r.update(status='rejected', reason='no_valid_masks')
                self.save('image', r)
                continue
            expected = [r['id'] + '.png']
            expected += [r['id'] + '_' + name + '.png'
                         for name, present in zip(('a', 'b'), available) if present]
            missing = [name for name in expected if not (directory / name).is_file()]
            if missing:
                self.requeue_image_review(r, ', '.join(missing))
            else:
                pending.append(r)
        return pending


    def image_batch(self, flush=False):
        self.guard('image'); self.pending_image_reviews(); jobs=[] if flush else ([r for r in self.records('image') if r['status']=='generated'] or self.next_jobs('image'))
        if not jobs:
            if flush: self.validate_pending_images()
            return 0
        batch_ages = Counter(self.image_age(r) for r in jobs)
        reused = sum((self.work/'candidates'/(r['id']+'.png')).exists() for r in jobs)
        log(f'[images] Batch: {len(jobs)} | adults={batch_ages["adult"]}, young={batch_ages["young"]} | recovered files={reused}')
        for r in jobs: r['status']='generated'; self.save('image',r)
        batch_started=time.monotonic(); index_started=time.monotonic()
        idx=self.image_index(); fresh=[]; images=[]
        print(f'[time] duplicate index: {time.monotonic()-index_started:.1f} s', flush=True)
        with self.models.stage('flux'):
            for r in progress(jobs, 'FLUX', len(jobs)):
                path=self.work/'candidates'/(r['id']+'.png')
                if not path.exists(): self.flux(r['prompt'],r['seed'],r['width'],r['height']).save(path)
                h=self.image_hash(path); r.update(sha256=h[0],phash=h[1]); why=self.image_duplicate(h,idx)
                if why: r.update(status='rejected',reason=why)
                else: idx.append(h); fresh.append(r); images.append(Image.open(path).convert('RGB'))
                self.save('image',r)
        log(f'[images] New={len(jobs)-reused}, recovered={reused}, after duplicate checks={len(fresh)} | reasons: {dict(Counter(r["reason"] for r in jobs if r["status"] == "rejected"))}')
        if not fresh:
            print('[images] Result: accepted 0', flush=True)
            return len(jobs)
        def report_corrupt(index, detail):
            log(f'[SAM] No candidate for {fresh[index]["id"]}: {detail}')
        am=self.sam_batch(images, [int(r['species']) for r in fresh], on_corrupt=report_corrupt)
        bm=self.yolo_batch(images)
        accepted_by_masks=0
        for r,im,a,b in zip(fresh,images,am,bm):
            species = int(r['species'])
            a=self.valid_mask(a,species,im.size); b=self.valid_mask(b,species,im.size)
            decision, merged, r['iou'] = self.segmentation_decision(species,a,b)
            if decision == 'agreement':
                self.accept_image(r,im,merged,'agreement',AGREEMENT_METHOD); accepted_by_masks+=1
            elif decision == 'no_valid_masks' or not self.c['use_vision_validator']:
                r.update(status='rejected',reason=decision); self.save('image',r)
            else:
                self.save_review_masks(r, (a, b), self.work/'candidates')
                r.update(status='pending', reason=decision); self.save('image',r)
        pending=self.pending_image_reviews()
        print(f'[images] Mask-checked {len(fresh)}; accepted by mask checks {accepted_by_masks}; awaiting validator {len(pending)}/{self.c["image_validator_threshold"]}', flush=True)
        accepted_by_validator = self.validate_pending_images() if len(pending) >= self.c['image_validator_threshold'] else 0
        print(f'[images] Result: accepted by mask checks {accepted_by_masks}, by validator {accepted_by_validator}; elapsed: {time.monotonic()-batch_started:.1f} s', flush=True)
        return len(jobs)


    def validate_pending_images(self):
        pending=self.pending_image_reviews()
        if not pending or not self.c['use_vision_validator']: return 0
        print(f'[images] Validator: checking {len(pending)}', flush=True)
        accepted=0
        # Legacy pending queues may already contain duplicates from older versions.
        accepted_index = [(r['sha256'], r['phash']) for r in self.records('image') if r['status'] == 'accepted']
        with self.models.stage('validator'):
            for r in progress(pending, 'Vision validator', len(pending)):
                h = (r['sha256'], r['phash'])
                why = self.image_duplicate(h, accepted_index)
                if why:
                    r.update(status='rejected', reason=why); self.save('image', r); continue
                try:
                    with Image.open(self.work/'candidates'/(r['id']+'.png')) as source:
                        im = source.convert('RGB')
                    masks = self.load_review_masks(r, self.work/'candidates')
                except FileNotFoundError as exc:
                    self.requeue_image_review(r, Path(exc.filename).name if exc.filename else str(exc))
                    continue
                mask,method=self.arbitrate_masks(r,im,masks)
                if mask is not None:
                    self.accept_image(r,im,mask,'arbiter',method); accepted+=1; accepted_index.append(h)
                else: r.update(status='rejected',reason=method)
                self.save('image',r)
        print(f'[images] Validator accepted {accepted} of {len(pending)}', flush=True)
        return accepted

    def preflight_image_checks(self, check):
        def flux_check():
            with self.models.stage('flux'):
                im=self.flux('A realistic photograph of one domestic cat, natural lighting',42,384,384); assert im.size==(384,384) and np.asarray(im).std()>5; im.save(self.work/'preflight/flux.png')
        row=self.pt.iloc[0]; im=Image.open(self.root/row.image_path).convert('RGB'); species=int(row.species)
        def seg_check(fn):
            masks=fn([im])[0]
            details=[{'class': CLASSES[int(c)-1], 'fraction': round(float(np.asarray(m).mean()), 4)} for c,m in masks]
            assert self.valid_mask(masks,species,im.size) is not None, f'No valid single-animal mask: expected {CLASSES[species-1]}, found {details}; image={row.image_path}'
        def vis_check():
            with self.models.stage('validator'): self.vision_probe()
        for n,fn in [('flux',flux_check),('sam',lambda:seg_check(lambda images: self.sam_batch(images, [species]))),('yolo',lambda:seg_check(self.yolo_batch))]: check(n,fn)
        if self.c['use_vision_validator']: check('validator_vision',vis_check)

    def build_image_job(self, r, group, row, rng, age):
        r.update(species=int(group[0]),breed=str(group[1]),width=int(self.c['image_width'] or row.width),height=int(self.c['image_height'] or row.height))
        scene=rng.choice(['indoors at home','in a garden','outdoors on grass','on a neutral background','on a sidewalk','in a park','on a sofa','in a kitchen','on a porch']); pose=rng.choice(['sitting','standing','lying down','looking at camera','walking','stretching','playing','resting']); edge='Partly occluded or unusual viewpoint, but clearly recognizable.' if r['scenario']=='edge' else 'Clearly visible animal.'
        r['variation']={'lighting':rng.choice(['soft daylight','golden hour','overcast light','indoor lamplight','window light','bright sunlight']), 'angle':rng.choice(['eye level','slightly above','low angle','three-quarter view','side view']), 'framing':rng.choice(['full body filling frame','full body with surroundings','medium distance']), 'background':rng.choice(['simple background','detailed background','softly blurred background']), 'quality':rng.choice(['sharp photograph','casual phone photo','slightly grainy photograph'])}
        r['variation']['age'] = age
        breed = r['breed'].replace('_', ' ')
        species = CLASSES[r['species']-1]
        if age == 'young':
            animal = 'kitten' if species == 'cat' else 'puppy'
            weeks = rng.randint(8, 26)
            r['variation']['age_weeks'] = weeks
            subject = f'one {breed} {animal}, exactly {weeks} weeks old, not fully grown'
            age_detail = (f'Clearly a juvenile {animal}, not an adult {species}: age-appropriate smaller body, youthful face and juvenile proportions, '
                          f'recognizable {breed} breed features. ' +
                          ('Soft baby fur and infant proportions.' if weeks <= 12 else 'Natural growing juvenile proportions, visibly not fully grown.'))
        else:
            subject = f'one fully grown adult {breed} {species}'
            age_detail = 'Mature adult proportions.'
        v=r['variation']; r['prompt']=f'Realistic pet photograph of exactly {subject}, {pose}, {scene}; {v["lighting"]}; {v["angle"]}; {v["framing"]}; {v["background"]}; {v["quality"]}. {age_detail} {edge} No text, no other animals.'


class ImagePipeline(ImagesMixin, PipelineCore):
    def __init__(self, cfg, *, segmentation_only=False):
        super().__init__(cfg, segmentation_only=segmentation_only, kinds=('image',))
