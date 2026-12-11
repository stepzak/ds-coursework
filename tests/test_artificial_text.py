"""CPU-only regression tests; never download weights or contact inference servers."""
import copy
from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'notebooks'))
from artificial.common import digest, normalize
from artificial.text import TextPipeline
from artificial.runtime import ModelManager
from artificial.hf_backend import HFTextBackend
from artificial.quality import text_fingerprint, require_text_quality


class Models:
    ready = True
    def __init__(self): self.calls = []
    @contextmanager
    def stage(self, role):
        self.calls.append(role)
        yield


class TextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        raw = self.root / 'data/raw/sentiment/sentiment labelled sentences'
        raw.mkdir(parents=True)
        rows = []
        for source, file in [('amazon','amazon_cells_labelled.txt'), ('imdb','imdb_labelled.txt'), ('yelp','yelp_labelled.txt')]:
            data = []
            for label in [0,1]:
                for split in ['train','validation','test']:
                    text = f'Original {source} {label} {split} review'
                    rows.append(dict(id=f'{source}_{label}_{split}',source=source,text=text,label=label,split=split))
                    data.append(f'{text}\t{label}')
            (raw/file).write_text('\n'.join(data))
        path=self.root/'data/processed/sentiment_splits.csv'
        path.parent.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(path,index=False)
        self.cfg = dict(repo=str(self.root),workspace=str(self.root/'results'),seed=42,
            resources=dict(timeout=1,minimum_gib=7,comfy_settle=0,keep_shared_text_model=True),
            generator=dict(engine='hf',model='test',revision='fixed',device='cpu',extra={'temperature':.9}),
            validator=dict(engine='hf',model='test',revision='fixed',device='cpu',extra={'temperature':0}),
            siebert='test-classifier',siebert_revision='fixed',siebert_threshold=.9,vader_threshold=.05,
            check_duplicates=True,fuzzy_min_chars=24,fuzzy_threshold=96,
            target_text=1,text_batch=4,text_validator_threshold=200,use_text_validator=True,
            class_distribution='original',edge_fraction=.2,attempt_factor=5)
        self.pipe = TextPipeline(copy.deepcopy(self.cfg))
        self.pipe.rt = self.pipe.rt.query("source=='amazon' and label==0").copy()
        self.pipe.models = Models()
        self.pipe.siebert = lambda texts: [{'label':0,'score':.99} for _ in texts]
        self.pipe.vader = lambda text: {'label':0,'compound':-.8}
        self.pipe.llm = lambda role,prompt,seed: json.dumps({'text':f'Terrible item, completely disappointed with experience number {seed}'}) if role=='generator' else '{"label":0,"natural":true}'

    def record(self, id='queued', status='pending', text='The product disappointed me completely'):
        row=dict(id=id,status=status,group=['amazon',0],text=text,label=0,seed=10,split='train',
                 reason='test',source='amazon',words_target=10,prompt='test')
        self.pipe.save('text',row)
        return row

    def test_pending_dedup_quota_and_flush(self):
        row=self.record()
        self.assertEqual(self.pipe.text_duplicate(row['text'],self.pipe.text_index()),'normalized_duplicate')
        self.assertEqual(self.pipe.next_jobs('text'),[])
        with patch('artificial.common.log'):
            self.pipe.run('text',count=1)
        self.assertEqual(self.pipe.records('text')[0]['status'],'accepted')
        self.assertNotIn('generator',self.pipe.models.calls)

    def test_legacy_pending_duplicates_only_accepted_once(self):
        self.record('one');self.record('two')
        self.pipe.text_batch(flush=True)
        self.assertEqual(sum(r['status']=='accepted' for r in self.pipe.records('text')),1)

    def test_bad_validator_schema_rejected_without_crash(self):
        for answer in ['[]','null','{"label":false,"natural":true}', '{"label":0,"natural":"yes"}']:
            with self.subTest(answer=answer):
                self.record()
                self.pipe.llm=lambda *args:answer
                self.pipe.text_batch(flush=True)
                row=self.pipe.records('text')[0]
                self.assertEqual((row['status'],row['reason']),('rejected','arbiter_invalid'))

    def test_manual_no_refills_quota_and_stale_review_blocked(self):
        row=self.record(status='accepted')
        review=pd.DataFrame([dict(row,human_ok='no')])
        path=self.pipe.work/'text_manual_review.csv'
        review.to_csv(path,index=False)
        self.pipe.run('text',count=1)
        records=self.pipe.records('text')
        self.assertEqual(next(r for r in records if r['id']==row['id'])['reason'],'manual_review')
        self.assertEqual(sum(r['status']=='accepted' for r in records),1)
        review['text']='Different text';review.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'text/label changed'):self.pipe.apply_manual_review()

    def test_resume_unchanged_and_changed_quality_blocked(self):
        self.pipe.run('text',count=1)
        records=list((self.pipe.work/'records/text').glob('*.json'))
        before={p.name:p.read_bytes() for p in records}
        self.pipe.run('text',count=1)
        self.assertEqual(before,{p.name:p.read_bytes() for p in records})
        self.pipe.c['siebert_threshold']=.95
        with self.assertRaisesRegex(RuntimeError,'Incompatible'):self.pipe.run('text',count=1)

    def test_input_change_blocked(self):
        self.pipe.experiment.verify('text',commit=True)
        p=self.root/'data/processed/sentiment_splits.csv'
        p.write_text(p.read_text()+'\n')
        with self.assertRaisesRegex(RuntimeError,'Incompatible'):self.pipe.experiment.verify('text',commit=True)

    def test_all_real_splits_in_duplicate_index(self):
        for text in self.pipe.reviews.text:
            self.assertEqual(self.pipe.text_duplicate(text,self.pipe.text_index()),'normalized_duplicate')

    def test_default_target_covers_original_before_cleaning(self):
        self.pipe.c['target_text']=None
        self.pipe.original_text_rows=len(self.pipe.reviews)+3
        self.assertEqual(sum(n for _,n,_ in self.pipe.plan('text')),len(self.pipe.reviews)+3)

    def test_llm_protocol_preserves_invalid_raw_response(self):
        del self.pipe.llm
        with patch.object(self.pipe,'_llm',return_value='not valid json'):
            self.assertEqual(self.pipe.llm('generator','test prompt',42),'not valid json')
        path=self.pipe.work/'logs/llm_text.jsonl'
        entry=json.loads(path.read_text().splitlines()[0])
        self.assertEqual((entry['prompt'],entry['response'],entry['seed']),('test prompt','not valid json',42))
        self.assertNotIn('Authorization',entry)

    def test_quality_notebook_plot_and_archive_with_stubbed_ppl(self):
        # Exercise real CPU t-SNE/export code. PPL inputs below are test fixtures, not inference.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        self.pipe.rt=self.pipe.reviews.query("split=='train'").copy()
        for _,parent in self.pipe.rt.iterrows():
            for i in range(3):
                row=self.record(id=f'{parent.id}_{i}',status='accepted',
                                text=f'Fresh synthetic opinion about {parent.source} sentiment {parent.label} item {i}')
                row.update(source=parent.source,label=int(parent.label),group=[parent.source,int(parent.label)])
                self.pipe.save('text',row)
        texts=pd.DataFrame(self.pipe.records('text'))
        logdir=self.pipe.work/'logs';logdir.mkdir(exist_ok=True)
        with (logdir/'llm_text.jsonl').open('w') as stream:
            for record in self.pipe.records('text'):
                stream.write(json.dumps(dict(role='generator',seed=record['seed'],prompt=record['prompt'],response=json.dumps({'text':record['text']})))+'\n')
        real=self.pipe.reviews
        scored=pd.concat([real.query("split=='train'").assign(dataset='real train'),texts.assign(dataset='synthetic')],ignore_index=True)
        scored['perplexity']=20.0
        scored.to_csv(self.pipe.work/'text_perplexity.csv',index=False)
        scored.groupby('dataset').perplexity.describe().to_csv(self.pipe.work/'text_quality_summary.csv')
        plt.figure();plt.plot([1,2],[3,4]);plt.savefig(self.pipe.work/'text_perplexity.png');plt.close()
        notebook=json.loads((ROOT/'notebooks/06_artificial_eda.ipynb').read_text())
        tsne=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'from sklearn.manifold import TSNE' in ''.join(c['source']))
        export=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'dataset_manifest = ' in ''.join(c['source']))
        env=dict(texts=texts,real_t=real,pd=pd,np=np,plt=plt,WORKSPACE=self.pipe.work,
                 ROOT=self.root,pipe=self.pipe,settings=types.SimpleNamespace(TEXT_TARGET=18),
                 normalize=normalize,scored=scored,model_id='test-only-ppl',revision='test-only',max_tokens=256)
        with patch.object(plt,'show'):
            exec(compile(tsne,'<EDA t-SNE>','exec'),env)
            exec(compile(export,'<EDA export>','exec'),env)
        archive=self.pipe.work/'artificial-text-dataset.zip'
        with zipfile.ZipFile(archive) as z:
            names=z.namelist()
            self.assertIn('synthetic/text/text_perplexity.csv',names)
            self.assertIn('synthetic/text/text_tsne.png',names)
            self.assertFalse(any(n.endswith('.py') or '.git/' in n or 'cache/' in n for n in names))
            manifest=json.loads(z.read('synthetic/text/dataset_manifest.json'))
            self.assertEqual(manifest['accepted'],18)
            for rel,sha in manifest['files'].items():
                self.assertEqual(hashlib.sha256(z.read('synthetic/text/'+rel)).hexdigest(),sha)
        source_sha=hashlib.sha256((self.root/'data/processed/sentiment_splits.csv').read_bytes()).hexdigest()
        records=self.pipe.records('text')
        require_text_quality(self.pipe.work,records,source_sha)
        records[0]['text']='Changed after quality report'
        with self.assertRaisesRegex(ValueError,'Набор изменился'):
            require_text_quality(self.pipe.work,records,source_sha)

    def test_colab_package_excludes_local_configuration(self):
        spec=importlib.util.spec_from_file_location('package_artificial_text',ROOT/'scripts/package_artificial_text.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        helpers=self.root/'notebooks/artificial';helpers.mkdir(parents=True)
        (helpers/'config.py').write_text('PRIVATE_LOCAL_CONFIGURATION')
        (helpers/'config.example.py').write_text('EXAMPLE=True')
        (self.root/'requirements-artificial-colab.txt').write_text('pandas\n')
        result=module.build(self.root,self.root/'bundle.zip')
        with zipfile.ZipFile(result['path']) as z:
            self.assertNotIn('notebooks/artificial/config.py',z.namelist())
            self.assertIn('notebooks/artificial/config.example.py',z.namelist())
            manifest=json.loads(z.read('bundle_manifest.json'))
            for name,meta in manifest.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),meta['sha256'])


class ResourcesTests(unittest.TestCase):
    def test_server_configuration_preserves_original_payload(self):
        settings=types.ModuleType('artificial.config')
        settings.__file__=str(ROOT/'notebooks/artificial/config.example.py')
        exec(compile(Path(settings.__file__).read_text(),settings.__file__,'exec'),settings.__dict__)
        with patch.dict(sys.modules,{'artificial.config':settings}):
            spec=importlib.util.spec_from_file_location('artificial.setup_for_test',ROOT/'notebooks/artificial/setup.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            cfg=module.make_config()
            self.assertNotIn('max_tokens',cfg['validator'])
            self.assertNotIn('device',cfg['validator'])
            settings.TEXT_GENERATOR_ENGINE=settings.VALIDATOR_ENGINE='hf'
            cfg=module.make_config()
            self.assertEqual(cfg['validator']['max_tokens'],128)
            self.assertEqual(cfg['generator']['max_tokens'],192)

    def manager(self,engine):
        role=dict(engine=engine,url='http://local/v1',model='same',revision='fixed',device='cuda')
        cfg=dict(generator=dict(role),validator=dict(role),use_text_validator=True,
                 siebert='classifier',siebert_revision_resolved=True,
                 resources=dict(timeout=1,minimum_gib=7,keep_shared_text_model=True))
        return ModelManager(cfg)

    def test_unknown_external_model_unloaded_before_memory_check(self):
        m=self.manager('rustingstrata')
        with patch.object(m,'request'),patch.object(m,'unload') as unload,patch('artificial.runtime.memory',return_value=(.2,16)):
            m.prepare(('text',))
            self.assertEqual(unload.call_count,1)
        m.loaded_role='generator'
        with patch.object(m,'wait',side_effect=lambda fn,*a,**k: self.assertTrue(fn())),patch('artificial.runtime.memory',return_value=(.2,16)):
            m.check_memory('generator')

    def test_hf_prepare_has_no_server_requests(self):
        m=self.manager('hf')
        with patch.object(m,'request',side_effect=AssertionError('No server for HF')),patch('artificial.hf_backend.resolve_revision',return_value='pinned'):
            m.prepare(('text',))
        self.assertEqual(m.cfg['generator']['revision'],'pinned')
        self.assertEqual(m.cfg['validator']['revision'],'pinned')


class HFBackendTests(unittest.TestCase):
    def test_generation_removes_prompt_and_uses_attention_mask_and_seed(self):
        class Inputs(dict):
            input_ids=types.SimpleNamespace(shape=(1,3))
            def to(self,device):return self
        class Output:
            def __getitem__(self,key):
                self.key=key
                return [7,8]
        output=Output()
        calls={}
        def generate(**kwargs):calls.update(kwargs);return output
        tokenizer=types.SimpleNamespace(pad_token_id=0,
            apply_chat_template=lambda *a,**k:'prompt',
            decode=lambda tokens,**kwargs:'{"text":"output"}')
        class Tokenizer:
            pad_token_id=0
            apply_chat_template=staticmethod(tokenizer.apply_chat_template)
            decode=staticmethod(tokenizer.decode)
            def __call__(self,*args,**kwargs):return Inputs(input_ids='ids',attention_mask='mask')
        backend=HFTextBackend();backend.model=types.SimpleNamespace(device='cuda',generate=generate)
        backend.tokenizer=Tokenizer()
        fake_torch=types.SimpleNamespace(inference_mode=nullcontext)
        seeds=[]
        with patch.dict(sys.modules,{'torch':fake_torch,'transformers':types.SimpleNamespace(set_seed=seeds.append)}),patch.object(backend,'load'):
            conf={'max_tokens':12,'extra':{'temperature':0},'max_input_tokens':10}
            result=backend.generate(conf,'prompt',42)
        self.assertEqual(result,'{"text":"output"}')
        self.assertEqual(output.key,(0,slice(3,None)))
        self.assertEqual(seeds,[42])
        self.assertFalse(calls['do_sample'])
        self.assertNotIn('temperature',calls)
        self.assertEqual(calls['attention_mask'],'mask')
        self.assertEqual(calls['max_new_tokens'],12)


if __name__=='__main__':unittest.main()
