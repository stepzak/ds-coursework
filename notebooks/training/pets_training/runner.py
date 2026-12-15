import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import VARIANTS
from .data import write_json
from .segmentation import CONDITIONS, evaluate, materialize_split, paired_bootstrap


def load_config(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if Path(result["model"]).name != "yolo26n-seg.yaml" or result["train"].get("pretrained") is not False:
        raise ValueError("Для обучения с нуля нужны yolo26n-seg.yaml и pretrained=False")
    if result["train"].get("amp") is not False:
        raise ValueError("В этом протоколе AMP выключен: автоматическая проверка Ultralytics может загружать pretrained-модель")
    return result


def environment():
    packages = {}
    for package in ("torch", "torchvision", "ultralytics", "numpy", "pandas", "scipy", "scikit-learn", "Pillow", "contourpy", "psutil"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    result = {"python": sys.version, "platform": platform.platform(), "packages": packages}
    try:
        import torch
        result["cuda"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            result["gpu"] = properties.name
            result["gpu_memory_gib"] = properties.total_memory / 1024 ** 3
    except ImportError:
        result["cuda_available"] = False
    return result


class ResourceMonitor:
    def __init__(self):
        self.peak_rss = 0
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        import psutil

        process = psutil.Process()
        while not self.stop_event.is_set():
            total = 0
            for item in [process, *process.children(recursive=True)]:
                try:
                    total += item.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_rss = max(self.peak_rss, total)
            self.stop_event.wait(0.2)

    def start(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


def fingerprint(config, train, validation, prepared):
    columns = ["id", "export_label"]
    selected = prepared.loc[prepared.id.isin(set(train.id) | set(validation.id)), columns].sort_values("id")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for frame in (train, validation):
        digest.update(frame.sort_values("id").to_csv(index=False).encode())
    for row in selected.itertuples():
        digest.update(row.id.encode())
        digest.update(Path(row.export_label).read_bytes())
    return digest.hexdigest()


def train_experiment(config, plan_folder, variant, prepared, destination, seed=42, resume=False):
    import torch
    from ultralytics import YOLO

    if variant not in VARIANTS:
        raise ValueError(f"Неизвестный вариант {variant}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Установите CUDA-сборку PyTorch и проверьте драйвер NVIDIA")
    destination = Path(destination).resolve()
    train = pd.read_csv(Path(plan_folder) / f"{variant}.csv")
    validation = pd.read_csv(Path(plan_folder) / "inner_validation.csv")
    selected = prepared.loc[prepared.id.isin(set(train.id) | set(validation.id))]
    missing = (set(train.id) | set(validation.id)) - set(selected.id)
    if missing:
        raise ValueError(f"Не экспортированы {len(missing)} изображений")
    if train.empty or train.empty_foreground.any():
        raise ValueError("В train не должно быть масок без достоверного foreground")
    if (selected.instances_proxy.eq(0) & selected.id.isin(train.id)).any():
        raise ValueError("В train есть маски, полностью потерянные при преобразовании в полигоны: исправьте их")
    low = selected.loc[selected.polygon_iou < config["minimum_polygon_iou"]]
    if len(low) and not config["allow_low_fidelity_polygons"]:
        raise ValueError(f"Нужна проверка {len(low)} неточных полигонов в polygon_audit.csv. Исправьте маски или явно разрешите приближение после просмотра")
    effective = {**config, "seed": seed}
    signature = fingerprint(effective, train, validation, prepared)
    metadata_path = destination / "experiment.json"
    previous = None
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise FileExistsError(f"{destination}: конфигурация или данные изменились; выберите другую папку результатов")
        if previous["status"] == "complete":
            best = Path(previous["best_checkpoint"])
            if not best.is_file():
                raise FileNotFoundError(best)
            return best
        if not resume:
            raise RuntimeError(f"Незавершённый запуск {destination}. Для продолжения установите resume=True")
    elif destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"{destination}: непустая папка без experiment.json")
    destination.mkdir(parents=True, exist_ok=True)
    data_yaml = materialize_split(prepared, train, validation, destination / "dataset")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model_path = destination / "weights/last.pt" if previous is not None else Path(config["model"])
    if previous is not None and not model_path.is_file():
        raise FileNotFoundError("Нет last.pt для продолжения. Используйте новую папку для перезапуска")
    model = YOLO(str(model_path))
    versions = environment()
    write_json(destination / "environment.json", versions)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (destination / "requirements-frozen.txt").write_text(freeze.stdout, encoding="utf-8")
    record = {"signature": signature, "status": "running", "config": effective, "variant": variant,
              "initial_weights_sha256": previous.get("initial_weights_sha256") if previous else None,
              "initialization": "random; architecture YAML; pretrained=False",
              "train": len(train), "train_groups": train.group.nunique(), "validation": len(validation),
              "sizes": train.kind.value_counts().to_dict(), "selection": "standard Ultralytics fitness on inner validation",
              "budget": "fixed epochs; different dataset sizes have different optimizer step counts"}
    progress_path = destination / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if previous and progress_path.exists() else {}
    count = {"optimizer_steps": progress.get("optimizer_steps", 0), "train_batches": progress.get("train_batches", 0)}
    elapsed_before = progress.get("elapsed_seconds", 0)
    write_json(metadata_path, record)
    monitor = ResourceMonitor()
    started = time.perf_counter()
    hook = []

    def after_step(optimizer, args, kwargs):
        count["optimizer_steps"] += 1

    def on_start(trainer):
        if previous is None:
            digest = hashlib.sha256()
            for name, value in trainer.model.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            record["initial_weights_sha256"] = digest.hexdigest()
            for other in destination.parent.glob("*/experiment.json"):
                sibling = json.loads(other.read_text(encoding="utf-8"))
                if sibling.get("config") == effective and sibling.get("initial_weights_sha256"):
                    if sibling["initial_weights_sha256"] != record["initial_weights_sha256"]:
                        raise RuntimeError("Начальные случайные веса вариантов различаются")
            write_json(metadata_path, record)
        hook.append(trainer.optimizer.register_step_post_hook(after_step))

    def on_batch(trainer):
        if trainer.batch_size != config["train"]["batch"]:
            raise RuntimeError("Ultralytics изменил batch. Проверьте память на пилоте и задайте общий batch всей серии")
        count["train_batches"] += 1

    def on_epoch(trainer):
        if trainer.epoch + 1 == config["train"]["epochs"]:
            # Ultralytics strips optimizer state when training returns.
            import shutil
            checkpoint = Path(trainer.last)
            resume_copy = checkpoint.with_name("last_full.pt")
            temporary = resume_copy.with_suffix(".pt.tmp")
            shutil.copyfile(checkpoint, temporary)
            temporary.replace(resume_copy)
        write_json(progress_path, {**count, "epoch": trainer.epoch + 1,
                                   "elapsed_seconds": elapsed_before + time.perf_counter() - started,
                                   "peak_ram_gib": max(progress.get("peak_ram_gib", 0), monitor.peak_rss / 1024 ** 3),
                                   "peak_vram_allocated_gib": max(progress.get("peak_vram_allocated_gib", 0), torch.cuda.max_memory_allocated() / 1024 ** 3),
                                   "peak_vram_reserved_gib": max(progress.get("peak_vram_reserved_gib", 0), torch.cuda.max_memory_reserved() / 1024 ** 3)})

    model.add_callback("on_train_start", on_start)
    model.add_callback("on_train_batch_end", on_batch)
    # The final validation also emits on_fit_epoch_end at epochs + 1.
    # Record only epochs for which Ultralytics has actually saved a checkpoint.
    model.add_callback("on_model_save", on_epoch)
    monitor.start()
    try:
        if previous is not None:
            model.train(resume=True, device=config["train"]["device"])
        else:
            model.train(data=str(data_yaml), project=str(destination.parent), name=destination.name,
                        exist_ok=True, seed=seed, **config["train"])
        best = Path(model.trainer.best).resolve()
        if not best.is_file() or count["optimizer_steps"] == 0:
            raise RuntimeError("Нет best.pt или не зарегистрировано ни одного шага оптимизатора")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        progress.update(
            elapsed_seconds=elapsed_before + time.perf_counter() - started,
            peak_ram_gib=max(progress["peak_ram_gib"], monitor.peak_rss / 1024 ** 3),
            peak_vram_allocated_gib=max(progress["peak_vram_allocated_gib"], torch.cuda.max_memory_allocated() / 1024 ** 3),
            peak_vram_reserved_gib=max(progress["peak_vram_reserved_gib"], torch.cuda.max_memory_reserved() / 1024 ** 3),
        )
        write_json(progress_path, progress)
        record.update(status="complete", best_checkpoint=str(best), resources=progress)
        write_json(metadata_path, record)
        return best
    except BaseException as error:
        record.update(status="interrupted", error=f"{type(error).__name__}: {error}")
        write_json(metadata_path, record)
        raise
    finally:
        monitor.stop()
        for handle in hook:
            handle.remove()
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_cv(config, plans, prepared, results, folds=None, variants=VARIANTS, resume=False):
    plans, results = Path(plans), Path(results)
    protocol = json.loads((plans / "protocol.json").read_text(encoding="utf-8"))
    folds = list(range(protocol["n_splits"])) if folds is None else list(folds)
    if set(variants) - set(protocol["variants"]):
        raise ValueError("Запрошенные варианты отсутствуют в плане")
    conditions = CONDITIONS if config["evaluate_cv_corruptions"] else ("clean",)
    for fold in folds:
        folder = plans / f"fold_{fold}"
        evaluation = pd.read_csv(folder / "evaluation.csv")
        for variant in variants:
            destination = results / f"fold_{fold}" / variant
            checkpoint = train_experiment(config, folder, variant, prepared, destination,
                                          seed=protocol["seed"] + fold, resume=resume)
            for condition in conditions:
                evaluate(checkpoint, evaluation, destination / "evaluation" / condition,
                         config["evaluation"], condition, protocol["seed"])
    return summarize_cv(results, plans)


def summarize_cv(results, plans):
    results, plans = Path(results), Path(plans)
    rows = []
    expected = pd.read_csv(plans / "plan.csv")
    for item in expected.itertuples():
        directory = results / f"fold_{item.fold}" / item.variant
        experiment_path = directory / "experiment.json"
        metrics_path = directory / "evaluation/clean/metrics.json"
        if not experiment_path.exists() or not metrics_path.exists():
            continue
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if experiment["status"] != "complete":
            continue
        scores = metrics["all_images"]
        rows.append({"fold": item.fold, "variant": item.variant, "train": item.train,
                     "R": item.R, "H": item.H, "S": item.S, "train_groups": item.groups,
                     "evaluation_groups": metrics["groups"], "miou": scores["miou"],
                     **{f"iou_{key}": value for key, value in scores["iou"].items()},
                     **experiment["resources"]})
    frame = pd.DataFrame(rows)
    results.mkdir(parents=True, exist_ok=True)
    frame.to_csv(results / "fold_metrics.csv", index=False)
    if frame.empty:
        return frame
    summary = frame.groupby("variant").agg(folds=("fold", "nunique"), miou_mean=("miou", "mean"),
                                            miou_sd=("miou", "std"), seconds_total=("elapsed_seconds", "sum"),
                                            peak_ram_gib=("peak_ram_gib", "max"),
                                            peak_vram_gib=("peak_vram_allocated_gib", "max"))
    expected_counts = expected.groupby("variant").fold.nunique()
    summary["expected_folds"] = expected_counts
    summary["complete"] = summary.folds == summary.expected_folds
    summary.to_csv(results / "cv_summary.csv")
    return summary


def final_evaluation(config, plans, prepared, results, seed=42, resume=False, variants=VARIANTS):
    plans, results = Path(plans), Path(results)
    variants = tuple(variants)
    if "R" not in variants or len(variants) != len(set(variants)) or set(variants) - set(VARIANTS):
        raise ValueError("Invalid final comparison variants")
    test = pd.read_csv(plans / "test.csv")
    rows = []
    for variant in variants:
        destination = results / variant
        checkpoint = train_experiment(config, plans, variant, prepared, destination, seed=seed, resume=resume)
        experiment = json.loads((destination / "experiment.json").read_text(encoding="utf-8"))
        clean = None
        for condition in CONDITIONS:
            measured = evaluate(checkpoint, test, destination / "test" / condition,
                                config["evaluation"], condition, seed)
            value = measured["all_images"]["miou"]
            if condition == "clean":
                clean = value
            rows.append({"variant": variant, "condition": condition, "miou": value,
                         "drop_pp": 100 * (clean - value),
                         "iou_background": measured["all_images"]["iou"]["background"],
                         "iou_cat": measured["all_images"]["iou"]["cat"],
                         "iou_dog": measured["all_images"]["iou"]["dog"],
                         "empty_foreground": measured["empty_foreground"],
                         "miou_nonempty": measured["nonempty_images"]["miou"],
                         "test_groups": measured["groups"], "train_groups": experiment["train_groups"],
                         **{name: experiment["sizes"].get(name, 0) for name in ("R", "H", "S")},
                         **experiment["resources"]})
    table = pd.DataFrame(rows)
    table.to_csv(results / "test_summary.csv", index=False)
    pairs = [("R", variant) for variant in variants if variant != "R"] + [("R_H", "R_H_S"), ("R_S", "R_H_S")]
    protocol = plans / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text(encoding="utf-8")).get("small_train") is not None:
        pairs.append(("R_H", "R_S"))
    intervals = []
    for reference, candidate in pairs:
        if reference not in variants or candidate not in variants:
            continue
        paths = [results / name / "test/clean/per_image.csv" for name in (reference, candidate)]
        interval = paired_bootstrap(*paths, samples=config["bootstrap_samples"], seed=seed)
        intervals.append({"reference": reference, "candidate": candidate, **interval})
    write_json(results / "paired_intervals.json", intervals)
    return table


def plot_curves(run):
    import matplotlib.pyplot as plt

    frame = pd.read_csv(Path(run) / "results.csv")
    frame.columns = frame.columns.str.strip()
    columns = [name for name in frame if name.startswith(("train/", "val/")) and "loss" in name]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    for name in columns:
        frame.plot(x="epoch", y=name, ax=axes[0 if name.startswith("train/") else 1])
    axes[0].set_title("Training loss")
    axes[1].set_title("Inner validation loss")
    figure.tight_layout()
    return figure
