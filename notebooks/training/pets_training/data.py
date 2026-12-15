import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from . import VARIANTS
from ..small_data import small_real, small_variants


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=convert), encoding="utf-8")


def read_parents(value):
    result = json.loads(value)
    if not isinstance(result, list) or any(not isinstance(x, str) or not x for x in result):
        raise ValueError("parent_ids должен быть JSON-массивом непустых ID")
    return result


def read_extra(path, kind, root):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "image_path", "mask_path", "group_id", "parent_ids"}
    if not required.issubset(frame):
        raise ValueError(f"{path}: отсутствуют столбцы {sorted(required - set(frame))}")
    if frame.empty or frame[list(required - {"parent_ids"})].eq("").any().any():
        raise ValueError(f"{path}: пустой набор или обязательные значения")
    frame["parents"] = frame.parent_ids.map(read_parents)
    frame["kind"] = kind
    frame["role"] = "extra"
    frame["stratum"] = "extra"
    return resolve_paths(frame, root)


def resolve_paths(frame, root):
    frame = frame.copy()
    for column in ("image_path", "mask_path"):
        frame[column] = frame[column].map(lambda x: str((Path(root) / x).resolve()))
        missing = frame.loc[~frame[column].map(lambda x: Path(x).is_file()), column]
        if len(missing):
            raise FileNotFoundError(f"{column}: отсутствуют {len(missing)} файлов, первый: {missing.iloc[0]}")
    return frame


def load_catalog(root, original, manual=None, synthetic=None):
    frame = pd.read_csv(original, keep_default_na=False)
    allowed = frame.split.isin(["train", "validation", "test"])
    frame = frame.loc[allowed].copy()
    if frame.empty or frame.id.duplicated().any():
        raise ValueError("Исходный манифест пуст или содержит повторяющиеся ID")
    frame["kind"] = "R"
    frame["role"] = frame.split.map({"train": "pool", "validation": "pilot_validation", "test": "test"})
    frame["group_id"] = frame.duplicate_group
    frame["stratum"] = frame.class_id.astype(str)
    frame["parents"] = [[] for _ in range(len(frame))]
    frames = [resolve_paths(frame, root)]
    for path, kind in ((manual, "H"), (synthetic, "S")):
        if path is not None:
            frames.append(read_extra(path, kind, root))
    result = pd.concat(frames, ignore_index=True)
    if result.id.duplicated().any():
        raise ValueError("ID должны быть уникальными между R, H и S")
    known = set(result.id)
    for row in result.itertuples():
        if set(row.parents) - known:
            raise ValueError(f"{row.id}: неизвестные родители {sorted(set(row.parents) - known)}")
        if row.id in row.parents:
            raise ValueError(f"{row.id}: ссылка на себя в parent_ids")
    parents = result.set_index("id").parents.to_dict()
    pending = set(parents)
    resolved = set()
    while pending:
        ready = {key for key in pending if set(parents[key]).issubset(resolved)}
        if not ready:
            raise ValueError("Циклические связи parent_ids")
        resolved.update(ready)
        pending.difference_update(ready)
    return result


def inspect_pair(row):
    with Image.open(row.image_path) as source:
        source.load()
        orientation = source.getexif().get(274, 1)
        rgb = np.asarray(source.convert("RGB"))
    with Image.open(row.mask_path) as source:
        source.load()
        mask = np.asarray(source)
    if orientation not in (0, 1):
        raise ValueError(f"{row.id}: сначала согласуйте EXIF-ориентацию изображения и маски")
    if mask.ndim != 2 or mask.shape != rgb.shape[:2]:
        raise ValueError(f"{row.id}: маска должна быть одноканальной и совпадать с размером RGB")
    if not set(np.unique(mask)).issubset({0, 1, 2, 255}):
        raise ValueError(f"{row.id}: допустимы только 0/1/2/255, цветные маски нужно преобразовать")
    gray = Image.fromarray(rgb).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coeff = dctn(np.asarray(gray, dtype=float), norm="ortho")[:8, :8].ravel()
    bits = coeff > np.median(coeff[1:])
    bits[0] = False
    digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    return {"id": row.id, "pixel_hash": digest,
            "image_hash": hashlib.sha256(Path(row.image_path).read_bytes()).hexdigest(),
            "mask_hash": hashlib.sha256(Path(row.mask_path).read_bytes()).hexdigest(),
            "phash": int.from_bytes(np.packbits(bits).tobytes(), "big"),
            "height": mask.shape[0], "width": mask.shape[1],
            "exif_orientation": int(orientation),
            "empty_foreground": not np.isin(mask, [1, 2]).any(),
            "ignore_fraction": float((mask == 255).mean()),
            "has_cat": bool((mask == 1).any()), "has_dog": bool((mask == 2).any())}


class Groups:
    def __init__(self, ids):
        self.parent = dict(zip(ids, ids))

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def audit_catalog(catalog, output, phash_threshold=6):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checks = pd.DataFrame([inspect_pair(row) for row in catalog.itertuples()])
    columns = ["id", "kind", "role", "group_id", "stratum", "parents", "image_path", "mask_path"]
    frame = catalog[columns].merge(checks, on="id", validate="one_to_one")
    groups = Groups(frame.id)
    for key in ("group_id", "pixel_hash"):
        for _, part in frame.groupby(key):
            ids = part.id.tolist()
            for other in ids[1:]:
                groups.union(ids[0], other)
    for row in frame.itertuples():
        for parent in row.parents:
            groups.union(row.id, parent)
    hashes = np.asarray(frame.phash.tolist(), dtype=np.uint64)
    lookup = np.array([x.bit_count() for x in range(256)], dtype=np.uint8)
    ids = frame.id.tolist()
    pairs = []
    for i, current in enumerate(hashes[:-1]):
        xor = np.bitwise_xor(current, hashes[i + 1:])
        distance = lookup[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for offset in np.flatnonzero(distance <= phash_threshold):
            j = i + 1 + int(offset)
            groups.union(ids[i], ids[j])
            pairs.append({"id_a": ids[i], "id_b": ids[j], "distance": int(distance[offset])})
    frame["group"] = frame.id.map(groups.find)
    test_groups = set(frame.loc[frame.role.eq("test"), "group"])
    frame["excluded_reason"] = ""
    frame.loc[~frame.role.eq("test") & frame.group.isin(test_groups), "excluded_reason"] = "linked_to_test"
    ranked = frame.assign(priority=frame.kind.map({"R": 0, "H": 1, "S": 2})).sort_values(["priority", "id"])
    repeated = ranked.loc[ranked.pixel_hash.duplicated(), "id"]
    frame.loc[frame.kind.ne("R") & frame.id.isin(repeated), "excluded_reason"] = "exact_duplicate"
    serial = frame.copy()
    serial["parent_ids"] = serial.parents.map(json.dumps)
    serial.drop(columns="parents").to_csv(output / "catalog.csv", index=False)
    frame.loc[frame.excluded_reason.ne("")].drop(columns="parents").to_csv(output / "exclusions.csv", index=False)
    pd.DataFrame(pairs, columns=["id_a", "id_b", "distance"]).to_csv(output / "near_duplicates.csv", index=False)
    write_json(output / "audit.json", {"rows": len(frame), "phash_threshold": phash_threshold,
                                     "excluded": frame.excluded_reason.value_counts().to_dict(),
                                     "empty_foreground": int(frame.empty_foreground.sum())})
    return frame


def checked_folds(frame, n_splits, seed):
    if frame.group.nunique() < n_splits:
        raise ValueError(f"Недостаточно независимых групп для {n_splits} фолдов")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_index, val_index in splitter.split(frame, frame.stratum, frame.group):
        train, val = frame.iloc[train_index], frame.iloc[val_index]
        if set(train.group) & set(val.group):
            raise ValueError("Пересечение групп")
        for flag in ("has_cat", "has_dog"):
            if not train[flag].any() or not val[flag].any():
                raise ValueError(f"В одном из фолдов отсутствует {flag}")
        yield train, val


def eligible_extras(frame, train):
    groups = set(train.group)
    extra = frame.kind.ne("R") & frame.excluded_reason.eq("") & frame.group.isin(groups)
    independent = frame.kind.ne("R") & frame.excluded_reason.eq("") & ~frame.group.isin(set(frame.loc[frame.kind.eq("R"), "group"]))
    return frame.loc[(extra | independent) & ~frame.empty_foreground].copy()


def variants_for(frame, train, small_train=None, seed=42):
    train = train.loc[~train.empty_foreground].copy()
    train = small_real(train, small_train, seed)
    extra = eligible_extras(frame, train)
    if small_train is not None:
        def classes(part):
            return part.has_cat.astype(int) + 2 * part.has_dog.astype(int)
        return small_variants(train, extra, classes, seed + 100)
    human = extra.loc[extra.kind.eq("H")]
    synthetic = extra.loc[extra.kind.eq("S")]
    if human.empty or synthetic.empty:
        raise ValueError("Для четырёх вариантов нужны допустимые непустые H и S в каждом обучающем фолде")
    return {"R": train, "R_H": pd.concat([train, human]), "R_S": pd.concat([train, synthetic]),
            "R_H_S": pd.concat([train, human, synthetic])}


def save_partition(path, frame):
    columns = ["id", "kind", "group", "image_path", "mask_path", "empty_foreground", "pixel_hash", "image_hash", "mask_hash"]
    frame[columns].sort_values("id").to_csv(path, index=False)


def development_parts(frame):
    available = frame.loc[frame.kind.eq("R") & frame.excluded_reason.eq("")]
    pilot_groups = set(available.loc[available.role.eq("pilot_validation"), "group"])
    validation = available.loc[available.group.isin(pilot_groups)]
    pool = available.loc[available.role.eq("pool") & ~available.group.isin(pilot_groups)]
    if pool.empty or validation.empty:
        raise ValueError("Нужны отдельные исходные train и validation: validation резервируется для пилота вне CV")
    for flag in ("has_cat", "has_dog"):
        if not pool[flag].any() or not validation[flag].any():
            raise ValueError(f"В обучении или зарезервированной validation отсутствует {flag}")
    return pool, validation


def make_plans(frame, output, n_splits=5, seed=42, require_extras=True, small_train=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pool, pilot_validation = development_parts(frame)
    test = frame.loc[frame.role.eq("test")].copy()
    save_partition(output / "test.csv", test)
    pilot = output / "pilot"
    pilot.mkdir(exist_ok=True)
    save_partition(pilot / "R.csv", small_real(pool.loc[~pool.empty_foreground], small_train, seed))
    save_partition(pilot / "inner_validation.csv", pilot_validation)
    summaries = []
    for fold, (outer_train, outer_eval) in enumerate(checked_folds(pool, n_splits, seed)):
        inner_train, inner_val = next(checked_folds(outer_train, n_splits, seed + fold + 1))
        folder = output / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        save_partition(folder / "inner_validation.csv", inner_val)
        save_partition(folder / "evaluation.csv", outer_eval)
        variants = (variants_for(frame, inner_train, small_train, seed + fold) if require_extras
                    else {"R": small_real(inner_train.loc[~inner_train.empty_foreground], small_train, seed + fold)})
        for variant, train in variants.items():
            for evaluation in (inner_val, outer_eval, test):
                if set(train.group) & set(evaluation.group):
                    raise ValueError("Утечка групп в плане эксперимента")
            save_partition(folder / f"{variant}.csv", train)
            summaries.append({"fold": fold, "variant": variant, "train": len(train),
                              "R": int(train.kind.eq("R").sum()), "H": int(train.kind.eq("H").sum()),
                              "S": int(train.kind.eq("S").sum()), "groups": train.group.nunique(),
                              "inner_validation": len(inner_val), "evaluation": len(outer_eval)})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "plan.csv", index=False)
    write_json(output / "protocol.json", {"seed": seed, "n_splits": n_splits,
                                         "variants": list(VARIANTS if require_extras else ["R"]),
                                         **({"small_train": small_train} if small_train is not None else {}),
                                         "test_rows": len(test), "selection": "Ultralytics fitness on inner validation",
                                         "pilot_validation": "original EDA validation, excluded from all outer CV folds",
                                         "budget": "fixed epochs; actual optimizer steps and time are logged"})
    return summary


def make_final_plans(frame, output, n_splits=5, seed=42, small_train=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train, validation = development_parts(frame)
    save_partition(output / "inner_validation.csv", validation)
    test = frame.loc[frame.role.eq("test")]
    save_partition(output / "test.csv", test)
    parts = variants_for(frame, train, small_train, seed)
    for variant, part in parts.items():
        if small_train is not None and set(part.group) & (set(validation.group) | set(test.group)):
            raise ValueError("Small final photo series overlaps evaluation groups")
        save_partition(output / f"{variant}.csv", part)
    if small_train is not None:
        write_json(output / "protocol.json", {"small_train": small_train, "seed": seed,
                                              "variants": list(parts), "test_rows": len(test)})
