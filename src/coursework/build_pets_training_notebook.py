import json
from pathlib import Path
from textwrap import dedent


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip()}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": dedent(text).strip()}


def build():
    cells = [
        markdown("""
        # Oxford-IIIT Pet: обучение YOLO26n-seg на обогащённых данных

        Модель взята из презентации преподавателя. Сравниваем R, R+H, R+S, R+H+S и контроль объёма при одинаковых реальных оценочных фолдах. H и S уже подготовлены: здесь они только подключаются.

        Архитектура создаётся из YAML со случайными весами; pretrained=False. Обучение не начинается, пока явно не включены соответствующие флаги. Ноутбук подготовлен для RTX 3060 Ti 8 ГБ, RAM 32 ГБ и Ryzen 7 5700X; реальная вместимость батча проверяется пилотом.
        """),
        markdown("""
        ## 1. Окружение на компьютере для обучения

        Откройте весь проект, а не только этот файл. Создайте отдельное окружение Python 3.12. Сначала установите CUDA-сборку `torch` и `torchvision` по [официальной инструкции PyTorch](https://pytorch.org/get-started/locally/), затем из корня проекта выполните:

        ```bash
        python -m pip install -r requirements-pets-training.txt
        python -m pip install -e .
        python -m jupyter lab
        ```

        Выберите это окружение как ядро. Предобученные веса не загружаются. AMP выключен, чтобы автоматическая проверка Ultralytics не скачивала отдельную pretrained-модель. Обновлять библиотеки между вариантами нельзя; фактические версии и hash начальных случайных весов фиксируются автоматически.
        """),
        code("""
        from pathlib import Path
        import sys

        ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
                     if (p / 'pyproject.toml').is_file() and (p / 'src/coursework').is_dir()), None)
        if ROOT is None:
            raise RuntimeError('Откройте Jupyter из папки проекта или укажите ROOT вручную')
        sys.path.insert(0, str(ROOT / 'src'))

        import os
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

        import json
        from copy import deepcopy
        import pandas as pd
        import numpy as np
        from PIL import Image
        from IPython.display import display
        from coursework.pets_training import VARIANTS
        from coursework.pets_training.data import load_catalog, audit_catalog, make_plans, make_final_plans
        from coursework.pets_training.segmentation import prepare_yolo, CONDITIONS
        from coursework.pets_training.runner import environment, load_config, train_experiment, run_cv, final_evaluation, plot_curves

        display(environment())
        """),
        markdown("""
        ## 2. Пути и переключатели

        Укажите CSV-манифесты уже готовых H и S. Их обязательные поля: `id,image_path,mask_path,group_id,parent_ids`. Пути считаются от ROOT; маски — одноканальные PNG 0/1/2/255. `parent_ids` — JSON-массив ID исходников, например `["Abyssinian_100"]`; для независимой генерации — `[]`. Связанные фото одного питомца/серии получают общий `group_id`.

        Пустые `docs/training_examples/pets/*.example.csv` — только заголовки формата. Подробности и примеры записей находятся в `PETS_TRAINING.md`. Для проверки только исходного набора включите BASELINE_ONLY; полное сравнение в этом режиме запрещено.
        """),
        code("""
        ORIGINAL = ROOT / 'data/processed/pets_splits.csv'
        MANUAL = ROOT / 'data/enrichment/pets/manual.csv'
        SYNTHETIC = ROOT / 'data/enrichment/pets/synthetic.csv'
        WORK = ROOT / 'data/prepared/pets_yolo26'
        RESULTS = ROOT / 'runs/pets_yolo26'
        CONFIG = ROOT / 'configs/pets_training.json'

        SEED = 42
        N_FOLDS = 5
        BASELINE_ONLY = False
        RUN_PILOT = False
        RUN_CV = False
        RUN_FINAL_TEST = False
        RESUME_INTERRUPTED = False

        config = load_config(CONFIG)
        pd.DataFrame([{'kind': 'R', 'path': ORIGINAL, 'exists': ORIGINAL.is_file()},
                      {'kind': 'H', 'path': MANUAL, 'exists': MANUAL.is_file()},
                      {'kind': 'S', 'path': SYNTHETIC, 'exists': SYNTHETIC.is_file()}])
        """),
        markdown("""
        ## 3. Входные данные и аудит утечек

        Проверяются размеры и метки масок, EXIF-ориентация, одинаковые RGB-пиксели, perceptual hash и связи `parent_ids`. Группы, связанные с официальным test, не допускаются в обучение. Точные повторы H/S исключаются; близкие совпадения группируются консервативно и сохраняются для просмотра. Это не распознавание личности животного: реальные ID серий нужно указать самостоятельно.

        Аудит читает все подключённые файлы и может занять несколько минут. Он не обучает модель.
        """),
        code("""
        catalog = load_catalog(ROOT, ORIGINAL,
                               manual=None if BASELINE_ONLY else MANUAL,
                               synthetic=None if BASELINE_ONLY else SYNTHETIC)
        audited = audit_catalog(catalog, WORK / 'audit', phash_threshold=6)
        display(audited.groupby(['kind', 'role', 'excluded_reason'], dropna=False).size().rename('rows').reset_index())
        display(audited.groupby(['kind', 'role']).empty_foreground.sum().rename('empty_masks').reset_index())
        """),
        markdown("""
        ## 4. Пять внешних фолдов и внутренняя валидация

        Официальный test остаётся отдельным. Исходная validation резервируется для подбора настроек пилота и не входит во внешние фолды. Исходный train делится на пять внешних фолдов; внутри обучающей части каждого фолда выделяется реальная валидация для выбора весов. H/S добавляются только в допустимую обучающую часть с учётом всех родителей и групп.

        Для контроля объёма берётся воспроизводимая подвыборка S размером с H. Баланс и состав подвыборки могут отличаться — объём сам по себе их не уравнивает. Пустые маски удаляются только из train; при оценке они сохраняются и отдельно учитываются в отчёте.
        """),
        code("""
        plan = make_plans(audited, WORK / 'plans', n_splits=N_FOLDS,
                          seed=SEED, require_extras=not BASELINE_ONLY)
        display(plan)
        print(f'Обучений в серии: {len(plan)}')
        """),
        markdown("""
        ## 5. Пиксельные маски и полигоны YOLO

        YOLO26n-seg выполняет сегментацию отдельных объектов и принимает полигоны. При экспорте каждая связная область становится отдельным приближённым объектом: соприкасающихся животных одного вида семантическая маска разделить не позволяет. Классы YOLO — 0 cat / 1 dog; фон не является объектом.

        Отверстия в полигонах заполняются, мелкие области могут теряться. Проверяем точность восстановления и сохраняем `polygon_audit.csv`. Это диагностика геометрии, а не точное воспроизведение внутренней растеризации YOLO. При низком IoU запуск останавливается: сначала просмотрите случаи и исправьте маски либо осознанно измените `allow_low_fidelity_polygons`.

        **Ограничение выбранной модели:** стандартный polygon-loss YOLO не поддерживает `ignore_index=255`. Неопределённая граница не передаётся как ignore в обучение. При семантической оценке 255 строго исключается по исходным PNG; это не устраняет ограничение обучения. Настоящие instance-маски из имеющихся семантических данных полностью восстановить нельзя.
        """),
        code("""
        prepared = prepare_yolo(audited, WORK / 'export', tolerance=0.5)
        display(prepared[['polygon_iou', 'holes_filled', 'discarded_components']].describe())
        review = prepared.loc[prepared.polygon_iou < config['minimum_polygon_iou']]
        display(review.head(20))
        print(f'Требуют просмотра: {len(review)}; экспортов: {len(prepared)}')
        """),
        markdown("""
        ## 6. Посмотреть реальные изображения и исходные маски

        Это проверка формата и разметки перед запуском. Серым показаны неопределённые пиксели. Для ручных и синтетических данных дополнительно проверьте, что размечены все видимые животные.
        """),
        code("""
        from coursework.pets_training.segmentation import mask_to_segments, rasterize_segments, save_gallery

        sample_dir = WORK / 'preview'
        sample_dir.mkdir(parents=True, exist_ok=True)
        preview = audited.groupby('kind', group_keys=False).head(2)
        for index, row in enumerate(preview.itertuples()):
            with Image.open(row.image_path) as source:
                image = source.convert('RGB')
            with Image.open(row.mask_path) as source:
                truth = np.asarray(source)
            segments, details = mask_to_segments(truth)
            reconstructed = rasterize_segments(segments, truth.shape)
            path = sample_dir / f'{index}.png'
            save_gallery(image, truth, reconstructed, path)
            print(row.id, row.kind, details, 'Prediction = восстановленная polygon-маска')
            display(Image.open(path))
        """),
        markdown("""
        ## 7. Настройки для RTX 3060 Ti

        Начальная конфигурация: YOLO26n-seg, 512×512, batch=4, float32, без кеширования изображений в RAM. Workers=0 работает и в Windows-ноутбуке. Если пилот не помещается в память, уменьшите batch и nbs до 2; сделайте это до полной серии для всех вариантов. Время и достаточность VRAM здесь не измерялись.

        Все варианты получают одинаковые настройки и число эпох; поэтому число обновлений и время различаются и записываются отдельно. Общие онлайн-аугментации одинаковы и не подменяют готовый набор S. Веса выбираются по стандартному fitness Ultralytics на внутренней валидации; внешняя метрика сравнения — семантический mIoU по исходным маскам.
        """),
        code("""
        display(config)
        assert config['model'] == 'yolo26n-seg.yaml'
        assert config['train']['imgsz'] == config['evaluation']['imgsz']
        assert config['train']['batch'] == config['train']['nbs']
        """),
        markdown("""
        ## 8. Короткий пилот на исходных данных

        Включайте только на компьютере для обучения. Пилот использует исходный train и отдельную исходную validation вне CV. Две эпохи проверяют загрузку, loss, обновления оптимизатора и сохранение весов; качество по ним не является итоговым результатом. После пилота проверьте кривые и расход памяти. Для обучения с нуля предварительно задано 100 эпох; достаточность числа эпох определите по внутренней валидации, затем зафиксируйте настройки полной серии.
        """),
        code("""
        if RUN_PILOT:
            pilot = deepcopy(config)
            pilot['train']['epochs'] = 2
            pilot['train']['save_period'] = -1
            pilot_checkpoint = train_experiment(pilot, WORK / 'plans/pilot', 'R', prepared,
                                                RESULTS / 'pilot/R', seed=SEED,
                                                resume=RESUME_INTERRUPTED)
            display(plot_curves(RESULTS / 'pilot/R'))
            print(pilot_checkpoint)
        else:
            print('Пилот выключен: RUN_PILOT=False')
        """),
        markdown("""
        ## 9. Полная серия: 25 обучений

        После фиксации конфигурации включите RUN_CV. Запуски выполняются последовательно. Для каждого варианта заново создаются модель и оптимизатор, seed одинаков внутри одного фолда. Сохраняются ID, конфигурация, версии, checkpoints, шаги, время, RAM/VRAM, IoU и примеры предсказаний на внешнем фолде.

        Завершённые запуски повторно не обучаются при совпадении конфигурации и манифестов. Для прерванного запуска используйте RESUME_INTERRUPTED=True. Если изменили данные или настройки, выберите новую RESULTS. При желании сначала передайте `folds=[0]` в run_cv; SD по одному фолду не интерпретируется.
        """),
        code("""
        if RUN_CV:
            if BASELINE_ONLY:
                raise RuntimeError('Для полного сравнения подключите готовые H и S')
            cv_summary = run_cv(config, WORK / 'plans', prepared, RESULTS / 'cv',
                                resume=RESUME_INTERRUPTED)
            display(cv_summary)
        else:
            print('Серия выключена: RUN_CV=False')
        """),
        markdown("""
        ## 10. Чтение результатов и кривых

        Среднее и SD считаются по одинаковым внешним фолдам. Столбец complete показывает, закончена ли серия. Нельзя использовать внешний фолд для ранней остановки или выбирать гиперпараметры по официальному test.
        """),
        code("""
        summary_path = RESULTS / 'cv/cv_summary.csv'
        if summary_path.exists():
            display(pd.read_csv(summary_path))
        else:
            print('Результатов CV пока нет')

        curve_path = RESULTS / 'cv/fold_0/R/results.csv'
        if curve_path.exists():
            display(plot_curves(curve_path.parent))
        """),
        markdown("""
        ## 11. Финальный реальный test и устойчивость

        Выполняйте после завершения выбора настроек и анализа CV. Это ещё пять обучений на всём допустимом исходном train с общей зарезервированной validation; затем все варианты оцениваются на одном официальном test. Test не участвует в подборе настроек.

        Искажения: яркость 0.7/0.4, Gaussian blur σ=1/2 пикселя, Gaussian noise σ=10/25 уровней RGB. Размер масок не меняется. Seed и шум для каждого ID одинаковы у всех вариантов. Считаются падение mIoU, IoU классов, результаты с пустыми аннотациями и без них, парные групповые bootstrap-интервалы прироста.
        """),
        code("""
        if RUN_FINAL_TEST:
            if BASELINE_ONLY:
                raise RuntimeError('Подключите H и S перед финальным сравнением')
            make_final_plans(audited, WORK / 'final_plans', n_splits=N_FOLDS, seed=SEED)
            final_summary = final_evaluation(config, WORK / 'final_plans', prepared,
                                             RESULTS / 'final', seed=SEED + 1000,
                                             resume=RESUME_INTERRUPTED)
            display(final_summary)
        else:
            print('Финальный test выключен: RUN_FINAL_TEST=False')
        """),
        markdown("""
        ## 12. Артефакты для отчёта

        Из `cv` возьмите fold_metrics.csv и cv_summary.csv; из `final` — test_summary.csv и paired_intervals.json. В каждой папке запуска есть experiment.json, environment.json, requirements-frozen.txt, results.csv, weights и галереи оценки. Отдельно добавьте уже учтённые затраты на подготовку H/S: время сбора, разметки, генерации и проверки.

        Укажите ограничения: исходные данные не содержат ID всех животных; grouping консервативен; полигоны приблизительны; native-loss не игнорирует 255; бюджет задан эпохами, а не одинаковым числом обновлений. Если интервал прироста включает ноль, убедительного подтверждения улучшения нет.

        Документация: [YOLO26n-seg](https://docs.ultralytics.com/tasks/segment/), [формат полигонов](https://docs.ultralytics.com/datasets/segment/), [настройки обучения](https://docs.ultralytics.com/modes/train/). На этом компьютере обучение и GPU-проверка не выполнялись.
        """),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3 (pets training)", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}, "cells": cells}
    for index, cell in enumerate(cells):
        cell["id"] = f"pets-training-{index:02}"
    root = Path(__file__).resolve().parents[2]
    target = root / "notebooks/07_pets_training.ipynb"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    print(build())
