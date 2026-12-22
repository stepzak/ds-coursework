import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from ..data_utils import EQUAL_BUDGET_VARIANTS, write_json
from ..runtime import ResourceMonitor, environment
from .data import TEXT_CONDITIONS, VARIANTS, encode, perturb_text


def create_model(vocabulary_size, config):
    import torch
    from torch import nn

    if config.get("pretrained") is not False or config["model"] != "TextCNN":
        raise ValueError("Нужна TextCNN со случайной инициализацией")

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, config["embedding_dimension"], padding_idx=0)
            self.convolutions = nn.ModuleList(nn.Conv1d(config["embedding_dimension"], config["channels"], width)
                                              for width in config["kernel_sizes"])
            self.dropout = nn.Dropout(config["dropout"])
            self.output = nn.Linear(config["channels"] * len(config["kernel_sizes"]), 2)

        def forward(self, values, lengths):
            features = self.embedding(values).transpose(1, 2)
            pooled = []
            for convolution, width in zip(self.convolutions, config["kernel_sizes"]):
                activation = torch.relu(convolution(features))
                valid_length = (lengths - width + 1).clamp(min=1)
                valid = torch.arange(activation.shape[2], device=values.device)[None, :] < valid_length[:, None]
                activation = activation.masked_fill(~valid[:, None, :], torch.finfo(activation.dtype).min)
                pooled.append(activation.max(dim=2).values)
            return self.output(self.dropout(torch.cat(pooled, dim=1)))

    return TextCNN()


def weight_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(torch, path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def seed_torch(torch, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(frame, vocab, config, shuffle=False, generator=None):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    values, lengths, statistics = encode(frame.text.tolist(), vocab, config["maximum_length"])
    data = TensorDataset(torch.as_tensor(values), torch.as_tensor(lengths), torch.as_tensor(frame.label.to_numpy(), dtype=torch.long))
    result = DataLoader(data, batch_size=config["batch_size"], shuffle=shuffle, generator=generator,
                        num_workers=config["workers"], pin_memory=config["device"].startswith("cuda"))
    return result, statistics


def infer(model, batches, device):
    import torch

    model.eval()
    predictions, probabilities, loss_total, count = [], [], 0.0, 0
    with torch.inference_mode():
        for values, lengths, labels in batches:
            values, lengths, labels = values.to(device), lengths.to(device), labels.to(device)
            logits = model(values, lengths)
            loss_total += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            count += len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return np.asarray(predictions), np.asarray(probabilities), loss_total / count


def classification_scores(truth, predicted, probabilities):
    return {"macro_f1": float(f1_score(truth, predicted, labels=[0, 1], average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(truth, predicted)),
            "roc_auc": float(roc_auc_score(truth, probabilities)) if len(np.unique(truth)) == 2 else None,
            "confusion": confusion_matrix(truth, predicted, labels=[0, 1]).tolist()}


def train_text(config, plan_folder, variant, destination, seed=42, resume=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if not torch.cuda.is_available() or not config["device"].startswith("cuda"):
        raise RuntimeError("Запускайте обучение в CUDA-окружении на компьютере с RTX 3060 Ti")
    if variant not in VARIANTS + EQUAL_BUDGET_VARIANTS:
        raise ValueError(variant)
    plan_folder, destination = Path(plan_folder), Path(destination)
    train = pd.read_csv(plan_folder / f"{variant}.csv", keep_default_na=False)
    validation = pd.read_csv(plan_folder / "inner_validation.csv", keep_default_na=False)
    vocab = json.loads((plan_folder / "vocabulary.json").read_text(encoding="utf-8"))
    effective = {**config, "seed": seed}
    signature = hashlib.sha256(json.dumps({"config": effective, "vocabulary": vocab}, sort_keys=True).encode()
                               + train.to_csv(index=False).encode() + validation.to_csv(index=False).encode()).hexdigest()
    metadata = destination / "experiment.json"
    previous = None
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise FileExistsError("Настройки или данные изменились: укажите новую папку результатов")
        if previous["status"] == "complete":
            checkpoint = destination / "best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            return checkpoint
        if not resume:
            raise RuntimeError("Есть прерванный запуск: включите resume=True либо укажите новую папку")
    elif destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    seed_torch(torch, seed)
    model = create_model(len(vocab), config).to(config["device"])
    initial_hash = weight_hash(model)
    for sibling_path in destination.parent.glob("*/experiment.json"):
        sibling = json.loads(sibling_path.read_text(encoding="utf-8"))
        if sibling.get("config") == effective and sibling.get("initial_weights_sha256") != initial_hash:
            raise RuntimeError("Начальные случайные веса вариантов различаются")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    train_loader, encoding_statistics = loader(train, vocab, config, shuffle=True, generator=generator)
    validation_loader, _ = loader(validation, vocab, config)
    epoch_start, steps, history, best_score, best_loss, elapsed_before = 0, 0, [], -1.0, float("inf"), 0.0
    if previous is not None:
        state = torch.load(destination / "last.pt", map_location=config["device"], weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch_start, steps = state["epoch"], state["optimizer_steps"]
        best_score, best_loss = state["best_score"], state["best_loss"]
        history = pd.read_csv(destination / "history.csv").iloc[:epoch_start].to_dict("records")
        torch.set_rng_state(state["rng_state"].cpu())
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng_state"]])
        generator.set_state(state["loader_state"].cpu())
        elapsed_before = state["elapsed_seconds"]
    record = {"signature": signature, "status": "running", "config": effective, "variant": variant,
              "initial_weights_sha256": initial_hash, "initialization": "random embeddings and convolutions; no pretrained weights",
              "train": len(train), "train_groups": train.group.nunique(), "validation": len(validation),
              "sizes": train.kind.value_counts().to_dict(), "encoding": encoding_statistics,
              "vocabulary": len(vocab), "selection": "inner validation macro-F1; tie broken by loss",
              "budget": "fixed epochs; actual optimizer steps are logged"}
    write_json(metadata, record)
    write_json(destination / "environment.json", environment())
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
    (destination / "requirements-frozen.txt").write_text(frozen.stdout, encoding="utf-8")
    write_json(destination / "vocabulary.json", vocab)
    monitor = ResourceMonitor()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    monitor.start()
    started = time.perf_counter()
    prior_resources = previous.get("resources", {}) if previous else {}
    try:
        for epoch in range(epoch_start, config["epochs"]):
            model.train()
            loss_total, count = 0.0, 0
            for values, lengths, labels in train_loader:
                values, lengths, labels = values.to(config["device"]), lengths.to(config["device"]), labels.to(config["device"])
                optimizer.zero_grad(set_to_none=True)
                logits = model(values, lengths)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss стал нечисловым")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
                optimizer.step()
                steps += 1
                loss_total += loss.item() * len(labels)
                count += len(labels)
            predicted, probability, validation_loss = infer(model, validation_loader, config["device"])
            measured = classification_scores(validation.label.to_numpy(), predicted, probability)
            improved = measured["macro_f1"] > best_score or (measured["macro_f1"] == best_score and validation_loss < best_loss)
            if improved:
                best_score, best_loss = measured["macro_f1"], validation_loss
                save_checkpoint(torch, destination / "best.pt", {"model": model.state_dict(), "config": config,
                                                                 "vocabulary": vocab, "epoch": epoch + 1,
                                                                 "initial_weights_sha256": initial_hash})
            resources = {"elapsed_seconds": elapsed_before + time.perf_counter() - started,
                         "optimizer_steps": steps, "epoch": epoch + 1,
                         "peak_ram_gib": max(prior_resources.get("peak_ram_gib", 0), monitor.peak_rss / 1024 ** 3),
                         "peak_vram_allocated_gib": max(prior_resources.get("peak_vram_allocated_gib", 0), torch.cuda.max_memory_allocated() / 1024 ** 3),
                         "peak_vram_reserved_gib": max(prior_resources.get("peak_vram_reserved_gib", 0), torch.cuda.max_memory_reserved() / 1024 ** 3)}
            history.append({"epoch": epoch + 1, "train_loss": loss_total / count, "validation_loss": validation_loss,
                            "validation_macro_f1": measured["macro_f1"], "validation_accuracy": measured["accuracy"], **resources})
            pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
            save_checkpoint(torch, destination / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                                             "epoch": epoch + 1, "optimizer_steps": steps,
                                                             "best_score": best_score, "best_loss": best_loss,
                                                             "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all(),
                                                             "loader_state": generator.get_state(), **resources})
            record["resources"] = resources
            write_json(metadata, record)
            print(f"{variant}: epoch={epoch + 1}, loss={loss_total / count:.4f}, validation F1={measured['macro_f1']:.4f}", flush=True)
        record["status"] = "complete"
        write_json(metadata, record)
        return destination / "best.pt"
    except BaseException as error:
        record.update(status="interrupted", error=f"{type(error).__name__}: {error}")
        write_json(metadata, record)
        raise
    finally:
        monitor.stop()
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()


def evaluate_text(checkpoint, frame, output, condition="clean", seed=42):
    import torch

    checkpoint, output = Path(checkpoint), Path(output)
    frame = frame.sort_values("id").reset_index(drop=True).copy()
    signature = hashlib.sha256(checkpoint.read_bytes() + frame.to_csv(index=False).encode()
                               + f"{condition}:{seed}".encode()).hexdigest()
    record_path = output / "metrics.json"
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["signature"] == signature:
            return record
        raise FileExistsError("Результат относится к другим данным или весам")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config, vocab = state["config"], state["vocabulary"]
    model = create_model(len(vocab), config).to(config["device"])
    model.load_state_dict(state["model"])
    frame["text"] = [perturb_text(row.text, condition, seed, row.id) for row in frame.itertuples()]
    batches, encoding_statistics = loader(frame, vocab, config)
    predicted, probability, loss = infer(model, batches, config["device"])
    measured = classification_scores(frame.label.to_numpy(), predicted, probability)
    per_source = {}
    for source, indices in frame.groupby("source").groups.items():
        indices = np.asarray(list(indices))
        per_source[source] = classification_scores(frame.iloc[indices].label.to_numpy(), predicted[indices], probability[indices])
    output.mkdir(parents=True, exist_ok=True)
    frame["prediction"], frame["positive_probability"] = predicted, probability
    frame.to_csv(output / "predictions.csv", index=False)
    record = {"signature": signature, "condition": condition, "rows": len(frame), "groups": frame.group.nunique(),
              "loss": loss, **measured, "per_source": per_source, "encoding": encoding_statistics}
    write_json(record_path, record)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return record


def macro_f1_matrix(matrix):
    matrix = np.asarray(matrix)
    denominator = matrix.sum(0) + matrix.sum(1)
    values = np.divide(2 * np.diag(matrix), denominator, out=np.zeros(2), where=denominator > 0)
    return float(values.mean())


def text_bootstrap(reference, candidate, samples=2000, seed=42):
    left = pd.read_csv(reference).sort_values("id").reset_index(drop=True)
    right = pd.read_csv(candidate).sort_values("id").reset_index(drop=True)
    if not left[["id", "group", "label"]].equals(right[["id", "group", "label"]]):
        raise ValueError("Нужны одинаковые реальные ID, метки и группы")
    groups = sorted(left.group.unique())
    if len(groups) < 2 or samples < 2:
        raise ValueError("Недостаточно групп или итераций")
    matrices = []
    for frame in (left, right):
        matrices.append(np.stack([confusion_matrix(part.label, part.prediction, labels=[0, 1])
                                  for _, part in frame.groupby("group", sort=True)]))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        selected = rng.integers(0, len(groups), size=len(groups))
        differences.append(macro_f1_matrix(matrices[1][selected].sum(0)) - macro_f1_matrix(matrices[0][selected].sum(0)))
    return {"delta_macro_f1": macro_f1_matrix(matrices[1].sum(0)) - macro_f1_matrix(matrices[0].sum(0)),
            "ci95": np.quantile(differences, [0.025, 0.975]).tolist(), "groups": len(groups), "samples": samples, "seed": seed}


def run_text_cv(config, plans, results, folds=None, resume=False):
    plans, results = Path(plans), Path(results)
    protocol = json.loads((plans / "protocol.json").read_text(encoding="utf-8"))
    folds = range(protocol["n_splits"]) if folds is None else folds
    conditions = TEXT_CONDITIONS if config["evaluate_cv_corruptions"] else ("clean",)
    for fold in folds:
        folder = plans / f"fold_{fold}"
        evaluation = pd.read_csv(folder / "evaluation.csv", keep_default_na=False)
        for variant in protocol["variants"]:
            destination = results / f"fold_{fold}" / variant
            best = train_text(config, folder, variant, destination, seed=protocol["seed"] + fold, resume=resume)
            for condition in conditions:
                evaluate_text(best, evaluation, destination / "evaluation" / condition, condition, protocol["seed"])
    return summarize_text_cv(results, plans)


def summarize_text_cv(results, plans):
    results = Path(results)
    expected = pd.read_csv(Path(plans) / "plan.csv")
    rows = []
    for item in expected.itertuples():
        folder = results / f"fold_{item.fold}" / item.variant
        if not (folder / "evaluation/clean/metrics.json").is_file():
            continue
        experiment = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        metrics = json.loads((folder / "evaluation/clean/metrics.json").read_text(encoding="utf-8"))
        if experiment["status"] != "complete":
            continue
        rows.append({"fold": item.fold, "variant": item.variant, "train": item.train, "R": item.R, "H": item.H,
                     "S": item.S, "train_groups": item.groups, "evaluation_groups": metrics["groups"],
                     "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"], **experiment["resources"]})
    frame = pd.DataFrame(rows)
    results.mkdir(parents=True, exist_ok=True)
    frame.to_csv(results / "fold_metrics.csv", index=False)
    if frame.empty:
        return frame
    summary = frame.groupby("variant").agg(folds=("fold", "nunique"), macro_f1_mean=("macro_f1", "mean"),
                                            macro_f1_sd=("macro_f1", "std"), seconds_total=("elapsed_seconds", "sum"),
                                            peak_ram_gib=("peak_ram_gib", "max"), peak_vram_gib=("peak_vram_allocated_gib", "max"))
    summary["expected_folds"] = expected.groupby("variant").fold.nunique()
    summary["complete"] = summary.folds == summary.expected_folds
    summary.to_csv(results / "cv_summary.csv")
    return summary


def final_text(config, plans, results, seed=42, resume=False):
    plans, results = Path(plans), Path(results)
    test = pd.read_csv(plans / "test.csv", keep_default_na=False)
    protocol = json.loads((plans / "protocol.json").read_text(encoding="utf-8"))
    variants = tuple(protocol["variants"])
    rows = []
    for variant in variants:
        destination = results / variant
        checkpoint = train_text(config, plans, variant, destination, seed=seed, resume=resume)
        experiment = json.loads((destination / "experiment.json").read_text(encoding="utf-8"))
        clean = None
        for condition in TEXT_CONDITIONS:
            measured = evaluate_text(checkpoint, test, destination / "test" / condition, condition, seed)
            if condition == "clean":
                clean = measured["macro_f1"]
            rows.append({"variant": variant, "condition": condition, "macro_f1": measured["macro_f1"],
                         "accuracy": measured["accuracy"], "roc_auc": measured["roc_auc"],
                         "drop_pp": 100 * (clean - measured["macro_f1"]),
                         "test_groups": measured["groups"], "train_groups": experiment["train_groups"],
                         **{name: experiment["sizes"].get(name, 0) for name in ("R", "H", "S")},
                         **experiment["resources"]})
    table = pd.DataFrame(rows)
    table.to_csv(results / "test_summary.csv", index=False)
    equal_budget_s = "R_S" if protocol.get("small_train") is not None else "R_S_control"
    pairs = [("R", name) for name in variants if name != "R"]
    pairs += [("R_H", equal_budget_s), ("R_H", "R_H_S"), ("R_S", "R_H_S")]
    intervals = []
    for reference, candidate in pairs:
        if reference not in variants or candidate not in variants:
            continue
        paths = [results / name / "test/clean/predictions.csv" for name in (reference, candidate)]
        intervals.append({"reference": reference, "candidate": candidate,
                          **text_bootstrap(*paths, samples=config["bootstrap_samples"], seed=seed)})
    write_json(results / "paired_intervals.json", intervals)
    return table


def plot_text_curves(run):
    import matplotlib.pyplot as plt

    frame = pd.read_csv(Path(run) / "history.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    frame.plot(x="epoch", y=["train_loss", "validation_loss"], ax=axes[0])
    frame.plot(x="epoch", y=["validation_macro_f1", "validation_accuracy"], ax=axes[1])
    figure.tight_layout()
    return figure
