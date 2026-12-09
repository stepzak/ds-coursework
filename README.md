# Курсовая работа

EDA отзывов Sentiment Labelled Sentences и сегментации Oxford-IIIT Pet, ручное обогащение реальными данными и проверка двух аннотаторов.

- [Отзывы: 17 пунктов EDA](notebooks/01_sentiment_eda.ipynb).
- [Животные: 25 пунктов EDA](notebooks/02_pets_eda.ipynb).
- [Ручная разметка, метрики и обогащение](notebooks/03_handmade_enrichment.ipynb).
- [Синтетические отзывы: генерация в Colab](notebooks/04_synthetic-sentiment.ipynb).


Данные: [скачать архив с Google Диска](https://drive.google.com/file/d/1UkZYZuKj3Q1VsWBcxfiCoP-jdbSye6KJ/view?usp=sharing). Если доступ ограничен, скачайте файл через Google-аккаунт, которому предоставлен доступ. Затем выполните восстановление из локального архива командой ниже.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/data_archive.py restore /path/to/frameworks-coursework-data-v2.tar.gz
```

## Состав архива

| Каталог | Содержание |
|---|---|
| data/raw/images/, data/raw/annotations/ | Oxford: исходные фото, маски и официальные списки |
| data/raw/sentiment/ | Исходные отзывы UCI |
| data/processed/ | CSV-разбиения, исходные и обогащённые наборы, PNG-маски |
| label_studio/images/ | 116 собранных фотографий |
| label_studio/annotations/ | Исторические initial/fixed, полные экспорты 1/2, аудит и метрики |
| label_studio/*_tasks.json, manifest.json | Задания, происхождение, авторы, лицензии |
| reports/tables/ | Таблицы EDA и аудита |


## Итоговые данные

- Отзывы: 156 обработанных двумя людьми, 142 принятых (61 Negative, 81 Positive), 14 Skip исключены. Обогащённый набор: train 2222, validation 446, test 446.
- Фото: два полных экспорта по 116 объектов; 115 валидных пар (64 Cat, 51 Dog). pet_092 исключён как игрушка: комментарий Toy вместо второй маски. Межаннотаторские IoU = 0.913159, Dice = 0.954239; это согласие людей, а не качество модели.
- Обогащённая сегментация: train 3035, validation 729, test 3669. Ещё 32 строки excluded_* сохраняются для аудита и не используются в обучении.
- Новые примеры добавлены только в train; нормализованные повторы текстов, файловые/RGB-дубликаты и pHash-кандидаты фотографий проверены.

Манифесты для обучения: data/processed/enriched/sentiment.csv и pets.csv. Используйте только строки train/validation/test. Все пути в CSV заданы относительно корня проекта.

Сегментация: 0 — фон, 1 — кошка, 2 — собака, 255 — ignore. Закрашивались только животные; незакрашенная область становится фоном. Итоговые маски новой партии находятся в data/processed/handmade/masks/full/agreement/: совпавшие пиксели сохраняются, разногласия получают 255. Обе исходные маски находятся рядом в annotator_1/ и annotator_2/. При обучении нужен `ignore_index=255`; маски масштабируются только nearest neighbour.

Историческая разметка initial/fixed не заменена новой. Официальный test Oxford сохранён, включая семь дефектных полностью фоновых масок; семь таких масок из trainval исключены из итогового обучения. Другие ограничения и формулы — в [README аннотаций](label_studio/README.md).

## Повторная упаковка

После изменения данных сначала выполните ноутбук 03, затем:

```bash
python scripts/data_archive.py pack --output deliverables/frameworks-coursework-data-v2.tar.gz
python scripts/data_archive.py verify deliverables/frameworks-coursework-data-v2.tar.gz
```

Упаковка обновляет data_archive.json; после повторной загрузки обновите download_url. Данные исключены из текущего Git-индекса и остаются на локальном диске. Файлы в прежних коммитах сохраняются: история Git не переписывалась.
