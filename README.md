# Курсовая работа

EDA по плану из журнала работ:

- [Отзывы: 17 пунктов](notebooks/01_sentiment_eda.ipynb).
- [Сегментация животных: 25 пунктов](notebooks/02_pets_eda.ipynb).


## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Исходные данные уже находятся в `data/raw/`: три TXT в `sentiment/sentiment labelled sentences/`, изображения в `images/`, аннотации в `annotations/`. Архивы и их происхождение сохранены в `data/sources.json`.

Необходимые результаты сохраняются в `data/processed/`: разбиения отзывов, разбиения животных, кандидаты близких изображений и PNG-маски. Графики и статистика отображаются в ноутбуках.

Сегментация: 0 — фон, 1 — кошка, 2 — собака; 255 — игнорируемая неопределённость исходного Oxford. В собственной разметке закрашиваются только животные, фон получается из незакрашенной области.

## Синтетические отзывы

Новый самостоятельный пайплайн: [генерация](notebooks/05_artificial_text_enrichment.ipynb) → [оценка качества и экспорт](notebooks/06_artificial_eda.ipynb). Схема отбора: генератор → SiEBERT/VADER → LLM для спорных случаев. Метрики и архив для ТЗ: перплексия DistilGPT-2, t-SNE, сравнение распределений и объём не менее 100% исходных 3000 записей. Данные не добавляются к исходному CSV автоматически; для последующего обучения используется `text_accepted.csv` со split=train.

Для Colab предусмотрен движок `hf`: PyTorch/Transformers выполняют модель непосредственно на GPU Colab. Ollama/RustingStrata остаются доступными для локального запуска. Используются также pandas, NumPy, RapidFuzz, VADER, scikit-learn и matplotlib; зависимости Colab перечислены в `requirements-artificial-colab.txt`. Версии фактической среды и ревизии HF-моделей сохраняются с результатами.

Создать пакет для загрузки на Диск:

```bash
python scripts/package_artificial_text.py
```

Подробные шаги запуска, соответствие требованиям и ограничения: [инструкция](docs/artificial-text-colab.md).

Проверки логики без скачивания моделей:

```bash
python -m unittest discover -s tests -v
```
