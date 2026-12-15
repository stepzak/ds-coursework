import hashlib
import json
from pathlib import Path

import contourpy
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from ..data_utils import write_json


CLASS_NAMES = ("background", "cat", "dog")
CONDITIONS = ("clean", "brightness_0.7", "brightness_0.4", "blur_1", "blur_2", "noise_10", "noise_25")


def simplify(points, tolerance):
    points = np.asarray(points, dtype=float)
    if len(points) < 4:
        return points
    anchor = int(np.argmax(((points - points[0]) ** 2).sum(axis=1)))
    ordered = np.concatenate([points[anchor:], points[:anchor], points[anchor:anchor + 1]])
    selected = {0, len(ordered) - 1}
    stack = [(0, len(ordered) - 1)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        a, b = ordered[start], ordered[end]
        inner = ordered[start + 1:end]
        vector = b - a
        length = float(vector @ vector)
        if length:
            factors = np.clip((inner - a) @ vector / length, 0, 1)
            distance = np.linalg.norm(inner - a - factors[:, None] * vector, axis=1)
        else:
            distance = np.linalg.norm(inner - a, axis=1)
        relative = int(distance.argmax())
        if distance[relative] > tolerance:
            pivot = start + 1 + relative
            selected.add(pivot)
            stack.extend([(start, pivot), (pivot, end)])
    return ordered[sorted(selected)[:-1]]


def mask_to_segments(mask, tolerance=0.5):
    if mask.ndim != 2 or not set(np.unique(mask)).issubset({0, 1, 2, 255}):
        raise ValueError("Ожидается одноканальная маска 0/1/2/255")
    height, width = mask.shape
    segments, holes, discarded = [], 0, 0
    for label in (1, 2):
        generator = contourpy.contour_generator(
            x=np.arange(width + 2, dtype=float) - 1,
            y=np.arange(height + 2, dtype=float) - 1,
            z=np.pad((mask == label).astype(float), 1), fill_type="OuterOffset")
        polygons, offsets = generator.filled(0.5, 1.5)
        for polygon, bounds in zip(polygons, offsets):
            holes += len(bounds) - 2
            outline = polygon[bounds[0]:bounds[1] - 1]
            outline = simplify(outline, tolerance)
            outline[:, 0] = np.clip(outline[:, 0], 0, width - 1)
            outline[:, 1] = np.clip(outline[:, 1], 0, height - 1)
            if len(np.unique(outline, axis=0)) < 3:
                discarded += 1
                continue
            coordinates = outline / np.array([width, height])
            segments.append((label - 1, coordinates))
    return segments, {"holes_filled": holes, "discarded_components": discarded}


def rasterize_segments(segments, shape):
    height, width = shape
    image = Image.new("L", (width, height), 0)
    painter = ImageDraw.Draw(image)
    for cls, points in segments:
        polygon = np.asarray(points) * [width, height]
        painter.polygon([tuple(map(int, point)) for point in polygon], fill=int(cls) + 1)
    return np.asarray(image)


def confusion(truth, prediction):
    if truth.shape != prediction.shape:
        raise ValueError("Размеры предсказания и эталонной маски различаются")
    valid = truth != 255
    if not set(np.unique(truth[valid])).issubset({0, 1, 2}):
        raise ValueError("Недопустимый класс в эталонной маске")
    if not set(np.unique(prediction)).issubset({0, 1, 2}):
        raise ValueError("Недопустимый класс в предсказании")
    return np.bincount((3 * truth[valid].astype(int) + prediction[valid]).ravel(), minlength=9).reshape(3, 3)


def scores(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    intersection = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.full(3, np.nan), where=union > 0)
    denominator = matrix.sum(0) + matrix.sum(1)
    dice = np.divide(2 * intersection, denominator, out=np.full(3, np.nan), where=denominator > 0)
    return {"miou": float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
            "pixel_accuracy": float(intersection.sum() / matrix.sum()) if matrix.sum() else None,
            "iou": {name: float(value) if np.isfinite(value) else None for name, value in zip(CLASS_NAMES, iou)},
            "dice": {name: float(value) if np.isfinite(value) else None for name, value in zip(CLASS_NAMES, dice)},
            "confusion": matrix.tolist()}


def prepare_yolo(catalog, output, tolerance=0.5):
    output = Path(output).resolve()
    images, labels = output / "images/all", output / "labels/all"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows = []
    selected = catalog.loc[~catalog.role.eq("test") & catalog.excluded_reason.eq("")]
    for row in selected.itertuples():
        stem = hashlib.sha256(row.id.encode()).hexdigest()
        image_path = images / f"{stem}.png"
        label_path = labels / f"{stem}.txt"
        with Image.open(row.image_path) as source:
            Image.fromarray(np.asarray(source.convert("RGB"))).save(image_path)
        with Image.open(row.mask_path) as source:
            mask = np.asarray(source)
        segments, details = mask_to_segments(mask, tolerance)
        label_path.write_text("\n".join(str(cls) + " " + " ".join(f"{v:.8f}" for v in points.ravel())
                                        for cls, points in segments), encoding="utf-8")
        rebuilt = rasterize_segments(segments, mask.shape)
        matrix = confusion(mask, rebuilt)
        measured = scores(matrix)
        foreground_iou = [measured["iou"][name] for name in ("cat", "dog") if (mask == CLASS_NAMES.index(name)).any()]
        rows.append({"id": row.id, "export_image": str(image_path), "export_label": str(label_path),
                     "instances_proxy": len(segments), "polygon_iou": min(foreground_iou) if foreground_iou else 1.0,
                     "ignore_fraction": float((mask == 255).mean()), **details})
    exported = pd.DataFrame(rows)
    exported.to_csv(output / "polygon_audit.csv", index=False)
    write_json(output / "conversion.json", {"tolerance": tolerance, "instance_rule": "one outer polygon per connected region",
                                           "ignore_in_training": False, "ignore_in_semantic_evaluation": True,
                                           "holes": "filled in YOLO polygons; original masks preserved",
                                           "polygon_audit_rasterizer": "Pillow at original resolution; YOLO rasterizer and mask downsampling may differ"})
    return exported


def materialize_split(prepared, train, validation, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = prepared.set_index("id")
    for name, frame in (("train", train), ("val", validation)):
        if frame.empty or not set(frame.id).issubset(index.index):
            raise ValueError(f"{name}: пустой набор или отсутствуют экспортированные изображения")
        paths = index.loc[frame.id, "export_image"]
        (output / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    config = {"path": str(output), "train": str(output / "train.txt"), "val": str(output / "val.txt"),
              "names": {0: "cat", 1: "dog"}}
    (output / "data.yaml").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return output / "data.yaml"


def perturb(image, condition, seed, image_id):
    if condition not in CONDITIONS:
        raise ValueError(f"Неизвестное искажение: {condition}")
    if condition == "clean":
        return image.copy()
    family, level = condition.split("_")
    if family == "brightness":
        return ImageEnhance.Brightness(image).enhance(float(level))
    if family == "blur":
        return image.filter(ImageFilter.GaussianBlur(float(level)))
    key = int.from_bytes(hashlib.sha256(f"{seed}:{image_id}".encode()).digest()[:8], "little")
    noise = np.random.default_rng(key).normal(size=(image.height, image.width, 3))
    result = np.clip(np.asarray(image, dtype=float) + float(level) * noise, 0, 255).astype(np.uint8)
    return Image.fromarray(result)


def semantic_prediction(result, shape):
    prediction = np.zeros(shape, dtype=np.uint8)
    if result.masks is None:
        return prediction
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidence = result.boxes.conf.cpu().numpy()
    if masks.shape[1:] != shape or len(masks) != len(classes):
        raise ValueError("Нужны маски исходного размера: используйте retina_masks=True")
    if not set(classes).issubset({0, 1}):
        raise ValueError("Чекпойнт должен быть дообучен на двух классах cat/dog")
    for index in np.argsort(confidence, kind="stable"):
        prediction[masks[index] > 0.5] = classes[index] + 1
    return prediction


def save_gallery(image, truth, prediction, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    colors = ListedColormap(["#263747", "#f59e42", "#3eb4aa", "#bdbdbd"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[1].imshow(np.where(truth == 255, 3, truth), cmap=colors, vmin=0, vmax=3)
    axes[2].imshow(prediction, cmap=colors, vmin=0, vmax=3)
    for axis, title in zip(axes, ("RGB", "Ground truth; gray = ignore", "Prediction")):
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(checkpoint, frame, output, settings, condition="clean", seed=42, model_factory=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = frame.sort_values("id").reset_index(drop=True)
    signature = hashlib.sha256(Path(checkpoint).read_bytes() + frame.to_csv(index=False).encode()
                               + json.dumps({"settings": settings, "condition": condition, "seed": seed}, sort_keys=True).encode()).hexdigest()
    record_path = output / "metrics.json"
    if record_path.exists():
        existing = json.loads(record_path.read_text(encoding="utf-8"))
        if existing.get("signature") == signature:
            return existing
        raise FileExistsError(f"{output}: результаты относятся к другой конфигурации")
    if model_factory is None:
        from ultralytics import YOLO
        model_factory = YOLO
    model = model_factory(str(checkpoint))
    if dict(model.names) != {0: "cat", 1: "dog"}:
        raise ValueError("Для оценки нужен дообученный чекпойнт с names={0:cat, 1:dog}")
    rows, total, nonempty = [], np.zeros((3, 3), dtype=np.int64), np.zeros((3, 3), dtype=np.int64)
    for position, row in enumerate(frame.itertuples()):
        with Image.open(row.image_path) as source:
            image = perturb(source.convert("RGB"), condition, seed, row.id)
        with Image.open(row.mask_path) as source:
            truth = np.asarray(source)
        result = model.predict(source=image, imgsz=settings["imgsz"], device=settings["device"],
                               conf=settings["confidence"], retina_masks=True, verbose=False,
                               max_det=settings["max_det"], augment=False, save=False)[0]
        predicted = semantic_prediction(result, truth.shape)
        matrix = confusion(truth, predicted)
        total += matrix
        is_empty = not np.isin(truth, [1, 2]).any()
        if not is_empty:
            nonempty += matrix
        rows.append({"id": row.id, "group": row.group, "empty_foreground": is_empty,
                     **{f"cm_{i}": int(value) for i, value in enumerate(matrix.ravel())}})
        if position < settings.get("gallery_count", 4):
            save_gallery(image, truth, predicted, output / f"example_{position}.png")
    per_image = pd.DataFrame(rows)
    per_image.to_csv(output / "per_image.csv", index=False)
    metrics = {"signature": signature, "condition": condition, "images": len(rows),
               "groups": frame.group.nunique(), "empty_foreground": sum(row["empty_foreground"] for row in rows),
               "all_images": scores(total), "nonempty_images": scores(nonempty)}
    write_json(record_path, metrics)
    del model
    return metrics


def paired_bootstrap(reference, candidate, samples=2000, seed=42):
    a = pd.read_csv(reference).sort_values("id").reset_index(drop=True)
    b = pd.read_csv(candidate).sort_values("id").reset_index(drop=True)
    if not a[["id", "group"]].equals(b[["id", "group"]]):
        raise ValueError("Парный бутстрэп требует одинаковых реальных ID и групп")
    columns = [f"cm_{i}" for i in range(9)]
    left = a.groupby("group", sort=True)[columns].sum().to_numpy()
    right = b.groupby("group", sort=True)[columns].sum().to_numpy()
    if len(left) < 2 or samples < 2:
        raise ValueError("Нужны минимум две группы и две итерации")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        selected = rng.integers(0, len(left), size=len(left))
        first = scores(left[selected].sum(0).reshape(3, 3))["miou"]
        second = scores(right[selected].sum(0).reshape(3, 3))["miou"]
        if first is not None and second is not None:
            deltas.append(second - first)
    if len(deltas) < samples * 0.95:
        raise ValueError("Слишком много выборок без оцениваемых пикселей")
    observed = scores(right.sum(0).reshape(3, 3))["miou"] - scores(left.sum(0).reshape(3, 3))["miou"]
    return {"delta_miou": observed, "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
            "groups": len(left), "samples": len(deltas), "seed": seed}
