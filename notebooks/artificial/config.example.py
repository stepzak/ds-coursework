# Скопируйте этот файл в config.py и настройте пути и модели.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Папка для результатов, кешей и локальных весов.
WORKSPACE = Path.home() / 'coursework-artificial'

# Если включена авторизация, задайте RUSTINGSTRATA_API_KEY в окружении.
VALIDATOR_ENGINE = 'rustingstrata'  # rustingstrata или ollama
VALIDATOR_URL = 'url'
VALIDATOR_MODEL = 'model'
VALIDATOR_TEMPERATURE = 0.0

# ComfyUI. Экспортируйте FLUX workflow в API format и положите сюда (сейчас лежит flux3_api_workflow.json)
COMFY_URL = 'url'
COMFY_WORKFLOW_PATH = ROOT / 'notebooks' / 'artificial' / 'flux3_api_workflow.json'
# (ID ноды, имя входа). None: определить автоматически, если вход однозначен.
COMFY_PROMPT = ('4', 'text')
COMFY_SEED = None
COMFY_WIDTH = None
COMFY_HEIGHT = None
COMFY_STEPS = None
COMFY_CFG = None
COMFY_OUTPUT_NODE = None

# None: размеры из train, steps и CFG из workflow.
IMAGE_WIDTH = None
IMAGE_HEIGHT = None
IMAGE_STEPS = None
IMAGE_CFG = None

# Чекпойнт SAM и файл весов YOLOE.
SAM_MODEL_PATH = 'sam3.1_multiplex_fp16.safetensors'  # checkpoint в ComfyUI
# Укажите абсолютный путь к локальным весам YOLOE.
YOLOE_MODEL_PATH = Path('/path/to/yoloe-26x-seg.pt')

# Проверка тональности и масок.
SAM_CONFIDENCE = 0.45
SAM_REFINE_ITERATIONS = 0  # 0 быстрее, 2 точнее, но медленнее
YOLOE_CONFIDENCE = 0.40
MASK_AGREEMENT_THRESHOLD = 0.80
# Минимум спорных примеров для запуска валидатора; остаток проверяется в конце.
IMAGE_VALIDATOR_THRESHOLD = 42
# None: размер исходного датасета; 'train': размер train; целое число: заданный объем.
IMAGE_TARGET = None
IMAGE_BATCH_SIZE = 100

USE_VISION_VALIDATOR = True

# Распределение классов: original (как train) или balanced (равные классы).
CLASS_DISTRIBUTION = 'original'
YOUNG_ANIMAL_FRACTION = 0.20  # целевая доля котят/щенков в каждой породе; закрытые породы дополняются
EDGE_FRACTION = 0.20  # доля сложных примеров
CHECK_DUPLICATES = True  # поиск похожих примеров; точные дубликаты удаляются всегда
SEED = 42  # None: случайный seed нового эксперимента
