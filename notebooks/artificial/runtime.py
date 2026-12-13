"""Sequential access to local inference engines on a single machine."""
import gc
import os
import shutil
import subprocess
import time
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import requests
import psutil


def headers(conf):
    key = os.environ.get(conf.get('key_env', 'LOCAL_LLM_API_KEY'))
    return {'Authorization': 'Bearer ' + key} if key else {}


_memory_source = None


def nvidia_free_gib():
    """Driver-level free VRAM, including allocations by other processes."""
    executable = shutil.which('nvidia-smi')
    if executable is None and os.name == 'nt':
        candidates = [Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvidia-smi.exe',
                      Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA Corporation' / 'NVSMI' / 'nvidia-smi.exe']
        executable = next((str(p) for p in candidates if p.is_file()), None)
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, '--id=0', '--query-gpu=memory.free',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5, check=True,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        # Single physical GPU, matching this pipeline's device-0 setup.
        free_mib = int(result.stdout.strip())
        return free_mib / 1024 if free_mib >= 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def memory():
    global _memory_source
    gpu = nvidia_free_gib()
    source = 'nvidia-smi'
    if gpu is None:
        source = 'PyTorch CUDA'
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
        except (ImportError, RuntimeError, OSError):
            pass
    if gpu is None:
        source = 'unavailable'
    if source != _memory_source:
        if gpu is None:
            print('[memory] WARNING: VRAM monitoring unavailable (nvidia-smi and PyTorch CUDA); VRAM threshold cannot be checked.', flush=True)
        else:
            print(f'[memory] VRAM monitoring: {source}', flush=True)
        _memory_source = source
    return gpu, psutil.virtual_memory().available / (1024 ** 3)


def memory_summary(gpu, ram):
    vram = 'unavailable' if gpu is None else f'{gpu:.2f} GiB'
    return f'VRAM {vram}, RAM {ram:.2f} GiB'


def release_torch():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class ModelManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.active = None
        self.ready = False
        self.settings = cfg['resources']
        self.loaded_role = None
        self.hf = None

    def resolve_role(self, role):
        conf = self.cfg[role]
        if conf.get('engine') != 'hf':
            return
        from .hf_backend import resolve_revision
        if not conf.get('model'):
            raise ValueError(f'Specify the Hugging Face model ID for {role}')
        if not conf.get('revision_resolved'):
            conf['revision'] = resolve_revision(conf['model'], conf.get('revision'))
            conf['revision_resolved'] = True

    def generate_hf(self, role, prompt, seed):
        if self.active != role:
            raise RuntimeError(f'{role} must run inside a managed stage')
        if self.hf is None:
            from .hf_backend import HFTextBackend
            self.hf = HFTextBackend()
        return self.hf.generate(self.cfg[role], prompt, seed)

    def release_text_models(self):
        if self.active is not None:
            raise RuntimeError('Stop the active stage before releasing models')
        if self.hf is not None:
            self.hf.unload()
        if self.loaded_role and self.cfg[self.loaded_role].get('engine') != 'hf':
            self.unload(self.loaded_role)
        self.loaded_role = None

    def request(self, role, method, path, **kwargs):
        conf = self.cfg[role]
        url = conf['url'].rstrip('/')
        if url.endswith('/v1'):
            url = url[:-3]
        r = requests.request(method, url + path, headers=headers(conf),
                             timeout=self.settings['timeout'], **kwargs)
        r.raise_for_status()
        return r

    def wait(self, fn, description, stable=0):
        deadline = time.monotonic() + self.settings['timeout']
        since = None
        while True:
            if fn():
                since = time.monotonic() if since is None else since
                if time.monotonic() - since >= stable:
                    return
            else:
                since = None
            if time.monotonic() >= deadline:
                raise RuntimeError('Timeout: ' + description)
            time.sleep(1)

    def ollama_models(self, role):
        return self.request(role, 'GET', '/api/ps').json()['models']

    def unload(self, role):
        print(f'[memory] Releasing {role}', flush=True)
        if role in ('generator', 'validator') and self.cfg[role].get('engine') == 'hf':
            if self.hf is not None:
                self.hf.unload()
        elif role in ('generator', 'validator') and self.cfg[role].get('engine', 'ollama' if role == 'generator' else 'rustingstrata') == 'ollama':
            target = self.cfg[role]['model']
            # Не выгружаем посторонние модели Ollama. Сопоставляем теги в том виде, в котором их вернул сервер.
            names = {m.get('name', m.get('model')) for m in self.ollama_models(role)}
            aliases = {target, target + ':latest'} if ':' not in target else {target}
            others = names - aliases
            if others:
                raise RuntimeError(f'Other Ollama models are loaded: {others}. Stop them manually.')
            for name in names:
                self.request(role, 'POST', '/api/generate', json={'model': name, 'keep_alive': 0, 'stream': False})
            self.wait(lambda: not self.ollama_models(role), 'Ollama model unload')
        elif role in ('generator', 'validator'):
            result = self.request(role, 'POST', '/api/unload', json={}).json()
            if result.get('unloaded') is not True:
                raise RuntimeError(f'RustingStrata did not confirm unload: {result}')
            self.wait(lambda: self.request(role, 'GET', '/health').json().get('unloaded') is True,
                      'RustingStrata unloaded state')
        elif role == 'flux':
            def idle():
                q = self.request('flux', 'GET', '/queue').json()
                return not q['queue_running'] and not q['queue_pending']
            self.wait(idle, 'ComfyUI queue to become idle')
            self.request('flux', 'POST', '/free', json={'unload_models': True, 'free_memory': True})
            # /free ставит запрос в очередь, а не подтверждает фактическую выгрузку.
            self.wait(idle, 'ComfyUI idle after free', stable=self.settings['comfy_settle'])
        release_torch()

    def shared_text_model(self):
        def identity(role):
            c = self.cfg[role]
            return (c.get('engine'), c.get('url', '').rstrip('/').removesuffix('/v1'),
                    c['model'], c.get('revision'), c.get('device'), c.get('dtype'))
        return self.settings.get('keep_shared_text_model', False) and identity('generator') == identity('validator')

    def check_memory(self, role):
        minimum = 0 if role == 'siebert' or (role in ('generator', 'validator') and self.shared_text_model() and getattr(self, 'loaded_role', None) in ('generator', 'validator')) else self.settings['minimum_gib']
        def enough():
            gpu, ram = memory()
            return (gpu is None or gpu >= minimum) and ram >= 2
        try:
            self.wait(enough, f'{role}: available VRAM >= {minimum} GiB, RAM >= 2 GiB', stable=2)
        except RuntimeError as exc:
            raise RuntimeError(f'{exc}; actual free memory: {memory_summary(*memory())}') from exc
        gpu, ram = memory()
        print(f'[memory] {role}: {memory_summary(gpu, ram)}', flush=True)

    def prepare(self, kinds):
        # Ноутбук предполагает монопольное использование указанных серверов и GPU.
        self.ready = False
        if self.active is not None:
            raise RuntimeError(f'Active stage: {self.active}')
        required = set()
        if 'text' in kinds: required.add('generator')
        if 'image' in kinds: required.add('flux')
        if ('text' in kinds and self.cfg['use_text_validator']) or ('image' in kinds and self.cfg['use_vision_validator']): required.add('validator')
        self.available = getattr(self, 'available', set())
        seen = set()
        for role in required:
            engine = self.cfg[role].get('engine', 'ollama' if role == 'generator' else 'rustingstrata') if role != 'flux' else 'flux'
            if engine == 'hf':
                self.resolve_role(role)
                self.available.add(role)
                continue
            path = {'ollama': '/api/ps', 'rustingstrata': '/health', 'flux': '/queue'}[engine]
            self.request(role, 'GET', path)
            self.available.add(role)
            key = (engine, self.cfg[role]['url'].rstrip('/').removesuffix('/v1'))
            if key not in seen:
                # On a fresh manager, an externally loaded model has unknown ownership/state.
                # Unload it once; otherwise the first call waits for VRAM occupied by itself.
                reuse = (set(kinds) == {'text'} and role in ('generator', 'validator')
                         and self.shared_text_model() and self.loaded_role is not None)
                if not reuse:
                    self.unload(role)
                seen.add(key)
        if ('text' in kinds and any(self.cfg[role].get('engine') == 'hf' for role in required if role in ('generator', 'validator'))
                and not self.cfg.get('siebert_revision_resolved')):
            from .hf_backend import resolve_revision
            self.cfg['siebert_revision'] = resolve_revision(self.cfg['siebert'], self.cfg.get('siebert_revision'))
            self.cfg['siebert_revision_resolved'] = True
        self.ready = True
        return 'Configured servers released; free memory: ' + memory_summary(*memory())

    @contextmanager
    def stage(self, role):
        if not self.ready or self.active is not None:
            raise RuntimeError('Resource manager is not ready or another stage is active.')
        if role in ('generator', 'validator', 'flux') and role not in self.available:
            raise RuntimeError(f'{role} is not available in the prepared resource manager.')
        if role == 'siebert' and memory()[1] < 2 and getattr(self, 'loaded_role', None) in ('generator', 'validator'):
            print('[memory] Insufficient RAM for SiEBERT; unloading shared model', flush=True)
            self.unload(self.loaded_role)
            self.loaded_role = None
        if role not in ('generator', 'validator', 'siebert') and getattr(self, 'loaded_role', None):
            self.unload(self.loaded_role)
            self.loaded_role = None
        if role in ('generator', 'validator') and getattr(self, 'loaded_role', None):
            old = self.loaded_role
            def identity(r):
                c = self.cfg[r]
                return (c.get('engine'), c.get('url', '').rstrip('/').removesuffix('/v1'),
                        c['model'], c.get('revision'), c.get('device'), c.get('dtype'))
            if identity(old) != identity(role):
                self.unload(old)
                self.loaded_role = None
        self.check_memory(role)
        self.active = role
        error = None
        started = time.monotonic()
        try:
            print(f'[memory] Starting {role}', flush=True)
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                if role in ('generator', 'validator'):
                    if self.shared_text_model() and error is None:
                        self.loaded_role = role
                    else:
                        self.unload(role)
                        self.loaded_role = None
                elif role == 'sam':
                    self.unload('flux')
                else:
                    self.unload(role)
            except BaseException as cleanup:
                self.ready = False
                if error is None:
                    raise
                error.add_note(f'Cleanup failed for {role}: {cleanup}. Resources will be prepared again on the next run.')
                print(f'[memory] Cleanup failed: {cleanup}', flush=True)
            finally:
                elapsed = time.monotonic() - started
                print(f'[time] {role}: {elapsed:.1f} s', flush=True)
                self.active = None


def managed(role):
    def decorate(fn):
        @wraps(fn)
        def wrapper(self, *args, **kwargs):
            with self.models.stage(role):
                return fn(self, *args, **kwargs)
        return wrapper
    return decorate
