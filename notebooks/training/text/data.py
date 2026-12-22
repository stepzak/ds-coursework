import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..data_utils import Groups, make_equal_budget_plans, read_parents, write_json
from ..small_data import SMALL_VARIANTS, small_real, small_variants


VARIANTS = ('R', 'R_H', 'R_S', 'R_H_S', 'R_S_control')
TEXT_CONDITIONS = ("clean", "uppercase", "whitespace", "typo_0.05", "typo_0.10")


def normalized(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(char).startswith("P") else char for char in text).split())


def tokens(text):
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", unicodedata.normalize("NFC", text).casefold())


def vocabulary(texts, maximum=20000, minimum_count=1):
    counts = Counter(token for text in texts for token in tokens(text))
    ordered = sorted((token for token, count in counts.items() if count >= minimum_count), key=lambda token: (-counts[token], token))
    return {"<PAD>": 0, "<UNK>": 1, **{token: index + 2 for index, token in enumerate(ordered[:maximum - 2])}}


def encode(texts, vocab, maximum_length):
    if maximum_length < 5:
        raise ValueError("maximum_length должен быть не меньше самого большого ядра CNN")
    values = np.zeros((len(texts), maximum_length), dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    unknown, total, truncated = 0, 0, 0
    for index, text in enumerate(texts):
        sequence = tokens(text)
        truncated += len(sequence) > maximum_length
        sequence = sequence[:maximum_length]
        if not sequence:
            raise ValueError("Пустая последовательность токенов")
        ids = [vocab.get(token, 1) for token in sequence]
        values[index, :len(ids)] = ids
        lengths[index] = len(ids)
        unknown += ids.count(1)
        total += len(ids)
    return values, lengths, {"unknown_fraction": unknown / total if total else 0,
                             "truncated_fraction": truncated / len(texts) if len(texts) else 0}


def load_text_catalog(original, manual=None, synthetic=None):
    original = Path(original)
    base = pd.read_csv(original, keep_default_na=False)
    base["kind"] = "R"
    base["role"] = base.split.map({"train": "pool", "validation": "pilot_validation", "test": "test"})
    base["group_id"] = base.normalized.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
    base["parents"] = [[] for _ in range(len(base))]
    frames = [base]
    for path, kind in ((manual, "H"), (synthetic, "S")):
        if path is None:
            continue
        extra = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"id", "text", "label", "source", "group_id", "parent_ids"}
        if not required.issubset(extra) or extra.empty:
            raise ValueError(f"{path}: требуется непустой CSV со столбцами {sorted(required)}")
        if extra[list(required - {"parent_ids"})].eq("").any().any():
            raise ValueError(f"{path}: пустые обязательные поля")
        extra["parents"] = extra.parent_ids.map(read_parents)
        extra["kind"] = kind
        extra["role"] = "extra"
        frames.append(extra)
    result = pd.concat(frames, ignore_index=True)
    result["label"] = pd.to_numeric(result.label, errors="raise")
    if not result.label.isin([0, 1]).all() or result.id.duplicated().any():
        raise ValueError("Требуются метки 0/1 и уникальные ID")
    result["label"] = result.label.astype(int)
    result["normalized"] = result.text.map(normalized)
    if result.normalized.eq("").any():
        raise ValueError("Найдены пустые тексты после нормализации")
    aliases = {row.id: row.id for row in result.itertuples()}
    alias_file = original.parent / "sentiment_all_rows.csv"
    if alias_file.exists():
        raw = pd.read_csv(alias_file, keep_default_na=False)
        representative = base.set_index("normalized").id.to_dict()
        aliases.update({row.id: representative[row.normalized] for row in raw.itertuples() if row.normalized in representative})
    result["parents"] = result.parents.map(lambda items: [aliases.get(item, item) for item in items])
    parents = result.set_index("id").parents.to_dict()
    resolved, pending = set(), set(parents)
    for key, items in parents.items():
        if set(items) - set(parents):
            raise ValueError(f"{key}: неизвестные родители {sorted(set(items) - set(parents))}")
    while pending:
        ready = {key for key in pending if set(parents[key]).issubset(resolved)}
        if not ready:
            raise ValueError("Циклические связи parent_ids")
        resolved.update(ready)
        pending.difference_update(ready)
    groups = Groups(result.id)
    for column in ("group_id", "normalized"):
        for _, group in result.groupby(column):
            ids = group.id.tolist()
            for other in ids[1:]:
                groups.union(ids[0], other)
    for row in result.itertuples():
        for parent in row.parents:
            groups.union(row.id, parent)
    result["group"] = result.id.map(groups.find)
    result["excluded_reason"] = ""
    test_groups = set(result.loc[result.role.eq("test"), "group"])
    result.loc[~result.role.eq("test") & result.group.isin(test_groups), "excluded_reason"] = "linked_to_test"
    conflicts = set(result.groupby("normalized").label.nunique().loc[lambda values: values > 1].index)
    conflict_groups = set(result.loc[result.normalized.isin(conflicts), "group"])
    result.loc[result.group.isin(conflict_groups), "excluded_reason"] = "conflicting_labels"
    ranked = result.assign(priority=result.kind.map({"R": 0, "H": 1, "S": 2})).sort_values(["priority", "id"])
    duplicate_ids = ranked.loc[ranked.normalized.duplicated(), "id"]
    result.loc[result.kind.ne("R") & result.id.isin(duplicate_ids) & result.excluded_reason.eq(""), "excluded_reason"] = "duplicate_text"
    result["stratum"] = result.source.astype(str) + "_" + result.label.astype(str)
    return result


def real_folds(frame, count, seed):
    if frame.group.nunique() < count:
        raise ValueError("Недостаточно независимых текстовых групп")
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    for left, right in splitter.split(frame, frame.stratum, frame.group):
        train, validation = frame.iloc[left], frame.iloc[right]
        if set(train.group) & set(validation.group) or train.label.nunique() != 2 or validation.label.nunique() != 2:
            raise ValueError("Недопустимый фолд: пересечение групп или отсутствует один из классов")
        yield train, validation


def text_variants(catalog, train, seed, small_train=None):
    linked = catalog.group.isin(set(train.group))
    independent = ~catalog.group.isin(set(catalog.loc[catalog.kind.eq("R"), "group"]))
    extras = catalog.loc[catalog.kind.ne("R") & catalog.excluded_reason.eq("") & (linked | independent)]
    if small_train is not None:
        return small_variants(train, extras, lambda frame: frame.label, seed + 100)
    human, synthetic = extras.loc[extras.kind.eq("H")], extras.loc[extras.kind.eq("S")]
    if human.empty or len(synthetic) < len(human):
        raise ValueError("Нужны допустимые H и S, причём S не меньше H для контроля объёма")
    control = synthetic.sort_values("id").sample(n=len(human), random_state=seed)
    return {"R": train, "R_H": pd.concat([train, human]), "R_S": pd.concat([train, synthetic]),
            "R_H_S": pd.concat([train, human, synthetic]), "R_S_control": pd.concat([train, control])}


def save_text(path, frame):
    frame[["id", "text", "label", "source", "kind", "group"]].sort_values("id").to_csv(path, index=False)


def plan_text(catalog, output, config, count=5, seed=42, baseline_only=False, final=False, small_train=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    serial = catalog.copy()
    serial["parent_ids"] = serial.parents.map(json.dumps)
    serial.drop(columns="parents").to_csv(output / "catalog.csv", index=False)
    available = catalog.loc[catalog.kind.eq("R") & catalog.excluded_reason.eq("")]
    pilot_groups = set(available.loc[available.role.eq("pilot_validation"), "group"])
    pilot_validation = available.loc[available.group.isin(pilot_groups)]
    pool = available.loc[available.role.eq("pool") & ~available.group.isin(pilot_groups)]
    if pool.empty or pilot_validation.empty:
        raise ValueError("Нужны отдельные train и validation из EDA: validation резервируется вне CV")
    if pool.label.nunique() != 2 or pilot_validation.label.nunique() != 2:
        raise ValueError("Оба класса должны присутствовать в train и зарезервированной validation")
    test = catalog.loc[catalog.role.eq("test")]
    if test.excluded_reason.eq("conflicting_labels").any():
        raise ValueError("Пополнение конфликтует с меткой test. Проверьте конфликты, не меняя эталонный test")
    save_text(output / "test.csv", test)
    pilot = output / "pilot"
    pilot.mkdir(exist_ok=True)
    pilot_train = small_real(pool, small_train, seed)
    save_text(pilot / "R.csv", pilot_train)
    save_text(pilot / "inner_validation.csv", pilot_validation)
    write_json(pilot / "vocabulary.json", vocabulary(pilot_train.text, config["maximum_vocabulary"], config["minimum_word_count"]))
    folds = [(0, (pool, pilot_validation), None)] if final else [
        (fold, next(real_folds(outer_train, count, seed + fold + 1)), outer_eval)
        for fold, (outer_train, outer_eval) in enumerate(real_folds(pool, count, seed))]
    rows = []
    for fold, (train, validation), evaluation in folds:
        folder = output if final else output / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        save_text(folder / "inner_validation.csv", validation)
        if evaluation is not None:
            save_text(folder / "evaluation.csv", evaluation)
        train = small_real(train, small_train, seed + fold)
        vocab = vocabulary(train.text, config["maximum_vocabulary"], config["minimum_word_count"])
        write_json(folder / "vocabulary.json", vocab)
        variants = {"R": train} if baseline_only else text_variants(catalog, train, seed + fold, small_train)
        for name, part in variants.items():
            for heldout in (validation, test, evaluation):
                if heldout is not None and set(part.group) & set(heldout.group):
                    raise ValueError("Утечка текстовых групп")
            save_text(folder / f"{name}.csv", part)
            _, _, statistics = encode(part.text.tolist(), vocab, config["maximum_length"])
            rows.append({"fold": fold, "variant": name, "train": len(part), "groups": part.group.nunique(),
                         "R": int(part.kind.eq("R").sum()), "H": int(part.kind.eq("H").sum()),
                         "S": int(part.kind.eq("S").sum()), "vocabulary": len(vocab), **statistics})
    result = pd.DataFrame(rows)
    result.to_csv(output / "plan.csv", index=False)
    write_json(output / "protocol.json", {"seed": seed, "n_splits": count, "final": final,
                                         "variants": ["R"] if baseline_only else list(VARIANTS if small_train is None else SMALL_VARIANTS),
                                         **({"small_train": small_train} if small_train is not None else {}),
                                         "selection": "inner validation macro-F1, tie broken by loss",
                                         "pilot_validation": "original EDA validation, excluded from all outer CV folds",
                                         "vocabulary": "common original R train only; fixed across variants"})
    return result


def perturb_text(text, condition, seed, image_id):
    if condition not in TEXT_CONDITIONS:
        raise ValueError(condition)
    if condition == "clean":
        return text
    if condition == "uppercase":
        return text.upper()
    if condition == "whitespace":
        return "  \n ".join(text.split())
    rate = float(condition.split("_")[1])
    key = int.from_bytes(hashlib.sha256(f"{seed}:{image_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(key)

    def change(match):
        word = match.group(0)
        draw, position = rng.random(), rng.random()
        if len(word) < 4 or draw >= rate:
            return word
        index = 1 + min(int(position * (len(word) - 3)), len(word) - 4)
        return word[:index] + word[index + 1] + word[index] + word[index + 2:]

    return re.sub(r"[A-Za-z]+", change, text)


def plan_equal_budget(cv, final, output):
    return make_equal_budget_plans(cv, final, output, text=True)
