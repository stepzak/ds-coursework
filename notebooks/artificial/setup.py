"""Сборка настроек и подготовка синтетических пайплайнов."""
from . import config as settings

def make_config(workspace=None):
    """Собрать настройки пайплайна из параметров выше."""
    return dict(
        repo=str(settings.ROOT),
        workspace=str(workspace or settings.WORKSPACE),
        cache_dir=str(settings.WORKSPACE / 'cache'),
        seed=settings.SEED,
        timeout=600,
        validator=dict(
            engine=settings.VALIDATOR_ENGINE,
            url=settings.VALIDATOR_URL,
            model=settings.VALIDATOR_MODEL,
            extra=dict(temperature=settings.VALIDATOR_TEMPERATURE, reasoning_effort='none'),
            key_env='RUSTINGSTRATA_API_KEY',
        ),
        resources=dict(
            timeout=180,
            comfy_settle=4,
            minimum_gib=7,
            keep_shared_text_model=False,
        ),
        flux=dict(
            url=settings.COMFY_URL,
            workflow=str(settings.COMFY_WORKFLOW_PATH),
            fields=dict(
                prompt=settings.COMFY_PROMPT,
                seed=settings.COMFY_SEED,
                width=settings.COMFY_WIDTH,
                height=settings.COMFY_HEIGHT,
                steps=settings.COMFY_STEPS,
                cfg=settings.COMFY_CFG,
            ),
            output_node=settings.COMFY_OUTPUT_NODE,
        ),
        image_width=settings.IMAGE_WIDTH,
        image_height=settings.IMAGE_HEIGHT,
        image_steps=settings.IMAGE_STEPS,
        image_cfg=settings.IMAGE_CFG,
        sam=str(settings.SAM_MODEL_PATH),
        yolo=str(settings.YOLOE_MODEL_PATH),
        target_image=settings.IMAGE_TARGET,
        image_batch=settings.IMAGE_BATCH_SIZE,
        classifier_batch=32,
        image_validator_threshold=settings.IMAGE_VALIDATOR_THRESHOLD,
        fuzzy_threshold=96,
        fuzzy_min_chars=24,
        phash_distance=4,
        check_duplicates=settings.CHECK_DUPLICATES,
        sam_conf=settings.SAM_CONFIDENCE,
        sam_refine_iterations=settings.SAM_REFINE_ITERATIONS,
        yolo_conf=settings.YOLOE_CONFIDENCE,
        iou_threshold=settings.MASK_AGREEMENT_THRESHOLD,
        min_foreground=0.01,
        max_foreground=0.98,
        edge_fraction=settings.EDGE_FRACTION,
        young_animal_fraction=settings.YOUNG_ANIMAL_FRACTION,
        attempt_factor=5,
        class_distribution=settings.CLASS_DISTRIBUTION,
        use_vision_validator=settings.USE_VISION_VALIDATOR,
    )


def initialize(kind):
    """Prepare shared caches, check the selected modality and construct its pipeline."""
    import importlib.util
    import os
    import shutil
    import sys

    dependencies = {
        'image': [
            'numpy', 'pandas', 'PIL', 'scipy', 'requests', 'torch',
            'ultralytics', 'psutil',
        ],
    }
    datasets = {
        'image': ('pets_splits.csv', '02_pets_eda'),
    }
    if kind not in dependencies:
        raise ValueError(f'Unknown modality: {kind}')
    workspace = settings.WORKSPACE.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
    os.environ['HF_HUB_ETAG_TIMEOUT'] = '30'
    for key, folder in [
        ('HF_HOME', 'huggingface'),
        ('TORCH_HOME', 'torch'),
        ('YOLO_CONFIG_DIR', 'ultralytics'),
    ]:
        os.environ[key] = str(workspace / 'cache' / folder)
    missing = [name for name in dependencies[kind] if importlib.util.find_spec(name) is None]
    print(
        'Python:', sys.version.split()[0],
        '| Free GiB:', round(shutil.disk_usage(workspace).free / 2**30, 1),
    )
    if missing:
        raise RuntimeError(f'Install dependencies: {missing}')
    filename, notebook = datasets[kind]
    if not (settings.ROOT / 'data' / 'processed' / filename).is_file():
        raise FileNotFoundError(f'Run {notebook} first')
    cfg = make_config(workspace)
    from .images import ImagePipeline

    pipe = ImagePipeline(cfg)
    print('Train:', len(pipe.pt), 'pets')
    return pipe
