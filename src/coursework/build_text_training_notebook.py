import json
from pathlib import Path

from .build_pets_training_notebook import code, markdown


def build():
    cells = [
        markdown("""
        # Sentiment: TextCNN с нуля на обогащённых данных

        Модель выбрана самостоятельно: случайные word embeddings → Conv1d с ядрами 3/4/5 → max pooling → классификация 0/1. Предобученных весов, embeddings и внешних токенизаторов нет. Сравниваем пять вариантов готовых данных на общей реальной оценке.

        Все флаги обучения выключены. Запускать обучение нужно позже на компьютере с RTX 3060 Ti.
        """),
        markdown("""
        ## 1. Окружение

        Используйте новое окружение Python 3.12. Сначала установите CUDA-сборку torch и torchvision по [официальной инструкции](https://pytorch.org/get-started/locally/), затем из корня проекта:

        ```bash
        python -m pip install -r requirements-text-training.txt
        python -m pip install -e .
        python -m jupyter lab
        ```

        Для обеих задач вместе можно установить requirements-training.txt. Откройте весь проект и выберите соответствующее ядро.
        """),
        code("""
        from pathlib import Path
        import sys
        import os

        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
                     if (p / 'pyproject.toml').is_file() and (p / 'src/coursework').is_dir()), None)
        if ROOT is None:
            raise RuntimeError('Откройте Jupyter из папки проекта или укажите ROOT вручную')
        sys.path.insert(0, str(ROOT / 'src'))

        import json
        from copy import deepcopy
        import pandas as pd
        from IPython.display import display
        from coursework.pets_training.runner import environment
        from coursework.text_training_data import load_text_catalog, plan_text, tokens, TEXT_CONDITIONS
        from coursework.text_training import train_text, run_text_cv, final_text, plot_text_curves

        display(environment())
        """),
        markdown("""
        ## 2. Подключение уже готовых пополнений

        Укажите пути к H и S. CSV: `id,text,label,source,group_id,parent_ids`; label=0/1, parent_ids — JSON-массив исходных ID, для независимых примеров `[]`. Связанные отзывы и производные держите в одной группе. Шаблоны в docs/training_examples/sentiment содержат только заголовки.
        """),
        code("""
        ORIGINAL = ROOT / 'data/processed/sentiment_splits.csv'
        MANUAL = ROOT / 'data/enrichment/sentiment/manual.csv'
        SYNTHETIC = ROOT / 'data/enrichment/sentiment/synthetic.csv'
        WORK = ROOT / 'data/prepared/textcnn'
        RESULTS = ROOT / 'runs/textcnn'
        config = json.loads((ROOT / 'configs/text_training.json').read_text(encoding='utf-8'))

        SEED = 42
        N_FOLDS = 5
        BASELINE_ONLY = False
        RUN_PILOT = False
        RUN_CV = False
        RUN_FINAL_TEST = False
        RESUME_INTERRUPTED = False

        display(config)
        display(pd.DataFrame([{'kind': kind, 'path': path, 'exists': path.is_file()}
                              for kind, path in [('R', ORIGINAL), ('H', MANUAL), ('S', SYNTHETIC)]]))
        """),
        markdown("""
        ## 3. Проверка текстов и происхождения

        Проверяются метки, нормализованные повторы, конфликты и связи с test. Производные допускаются только вместе с обучающими группами родителей. Семантические перефразирования автоматически не распознаются: их происхождение должно быть записано в parent_ids/group_id.
        """),
        code("""
        catalog = load_text_catalog(ORIGINAL,
                                    manual=None if BASELINE_ONLY else MANUAL,
                                    synthetic=None if BASELINE_ONLY else SYNTHETIC)
        display(catalog.groupby(['kind', 'role', 'excluded_reason'], dropna=False).size().rename('rows').reset_index())
        display(catalog.loc[catalog.excluded_reason.ne(''), ['id', 'kind', 'excluded_reason']].head(20))
        """),
        markdown("""
        ## 4. Фолды и пять вариантов

        Test остаётся отдельным; validation исходного EDA резервируется для настройки пилота вне CV, а train образует пул пяти внешних фолдов. Внутри каждого train выделяется реальная validation. Для всех вариантов сохраняются одинаковые оценочные ID и общий словарь, построенный только по R-train; H/S не расширяют его.
        """),
        code("""
        plan = plan_text(catalog, WORK / 'plans', config, count=N_FOLDS,
                         seed=SEED, baseline_only=BASELINE_ONLY)
        display(plan)
        print(f'Обучений в серии: {len(plan)}')
        """),
        markdown("""
        ## 5. Токенизация и ограничения

        Сохраняются отрицания, апострофы и пунктуация; регистр нормализуется. Неизвестные слова H/S становятся UNK: их доля есть в плане. Одинаковый словарь сохраняет одинаковую форму и начальные веса embeddings; это ограничивает пользу новых слов пополнения и должно быть указано в выводах.
        """),
        code("""
        sample = catalog.loc[catalog.kind.eq('R'), ['id', 'text', 'label']].head(5).copy()
        sample['tokens'] = sample.text.map(tokens)
        display(sample)
        assert 'not' in tokens('It is not good!')
        assert config['maximum_length'] >= max(config['kernel_sizes'])
        assert config['pretrained'] is False
        """),
        markdown("""
        ## 6. Пилот со случайных весов

        Начальные настройки: embedding 128, 64 канала на ядро, dropout 0.3, batch 32, AdamW. Пилот использует исходный train и зарезервированную validation вне CV. Две эпохи проверяют loss, обновления, память и сохранение модели. По внутренней validation определите настройки основной серии; затем зафиксируйте их для всех вариантов.
        """),
        code("""
        if RUN_PILOT:
            pilot = deepcopy(config)
            pilot['epochs'] = 2
            pilot_checkpoint = train_text(pilot, WORK / 'plans/pilot', 'R', RESULTS / 'pilot/R',
                                          seed=SEED, resume=RESUME_INTERRUPTED)
            display(plot_text_curves(RESULTS / 'pilot/R'))
            print(pilot_checkpoint)
        else:
            print('Пилот выключен: RUN_PILOT=False')
        """),
        markdown("""
        ## 7. Полная серия — 25 обучений

        Внутри фолда совпадают начальные веса, seed и гиперпараметры; модель и оптимизатор создаются заново. Для выбора checkpoint используется macro-F1 внутренней validation, при равенстве — меньший loss. Число эпох общее, фактические шаги и время записываются отдельно.
        """),
        code("""
        if RUN_CV:
            if BASELINE_ONLY:
                raise RuntimeError('Для полного сравнения подключите готовые H и S')
            cv_summary = run_text_cv(config, WORK / 'plans', RESULTS / 'cv',
                                     resume=RESUME_INTERRUPTED)
            display(cv_summary)
        else:
            print('Серия выключена: RUN_CV=False')
        """),
        markdown("""
        ## 8. Результаты фолдов и кривые

        Основная метрика — macro-F1, дополнительные — accuracy, ROC-AUC, матрица ошибок и показатели по источникам. SD имеет смысл после нескольких завершённых фолдов. Для продолжения прерванного запуска используйте RESUME_INTERRUPTED=True; при изменении настроек задайте новую RESULTS.
        """),
        code("""
        summary_path = RESULTS / 'cv/cv_summary.csv'
        if summary_path.exists():
            display(pd.read_csv(summary_path))
        else:
            print('Результатов CV пока нет')

        curve_path = RESULTS / 'cv/fold_0/R/history.csv'
        if curve_path.exists():
            display(plot_text_curves(curve_path.parent))
        """),
        markdown("""
        ## 9. Финальный test и устойчивость

        После фиксации протокола выполняются ещё пять обучений на всём допустимом исходном train с общей зарезервированной validation. На одном test проверяются чистые отзывы, верхний регистр, лишние пробелы и внутренние перестановки букв с вероятностью 5%/10% на слово. Регистр и пробелы должны давать инвариантность из-за токенизации; опечатки проверяют отдельную устойчивость.
        """),
        code("""
        if RUN_FINAL_TEST:
            if BASELINE_ONLY:
                raise RuntimeError('Подключите H и S перед финальным сравнением')
            plan_text(catalog, WORK / 'final_plans', config, count=N_FOLDS, seed=SEED, final=True)
            final_summary = final_text(config, WORK / 'final_plans', RESULTS / 'final',
                                        seed=SEED + 1000, resume=RESUME_INTERRUPTED)
            display(final_summary)
        else:
            print('Финальный test выключен: RUN_FINAL_TEST=False')
        """),
        markdown("""
        ## 10. Что приложить к курсовой

        cv_summary.csv содержит среднее/SD по фолдам; test_summary.csv — качество и падение при искажениях; paired_intervals.json — групповые парные 95% интервалы прироста macro-F1. В папках запусков сохранены словарь, случайная инициализация, конфигурация, версии, checkpoints, история и расходы времени/памяти.

        Укажите долю UNK и усечения, ограничения коротких англоязычных отзывов, возможный шум разметки и неполноту группировки. Добавьте уже известные затраты на подготовку H/S. Обучение и GPU-проверка здесь не выполнялись.
        """),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"text-training-{index:02}"
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3 (text training)", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}, "cells": cells}
    target = Path(__file__).resolve().parents[2] / "notebooks/08_text_training.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    print(build())
