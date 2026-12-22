import json
from pathlib import Path

import numpy as np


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


EQUAL_BUDGET_VARIANTS = ("R_S_equal", "R_H_S_equal")


def make_equal_budget_plans(cv, final, root, *, text=False, audit=None):
    """Reuse the original splits and add the two equal-budget variants."""
    import hashlib
    import pandas as pd

    cv, final, root = map(Path, (cv, final, root))
    manifest = []
    if audit is not None:
        audit = audit.set_index("id")

    def table(path):
        return pd.read_csv(path, keep_default_na=False)
    for mode, source in (("cv", cv), ("final", final)):
        rows = []
        dest = root / mode
        for fold in (range(5) if mode == "cv" else [0]):
            origin = source / f"fold_{fold}" if mode == "cv" else source
            target = dest / f"fold_{fold}" if mode == "cv" else dest
            target.mkdir(parents=True, exist_ok=True)
            file_names = ["inner_validation.csv", "evaluation.csv" if mode == "cv" else "test.csv"]
            if text:
                file_names.append("vocabulary.json")
            for name in file_names:
                payload = (origin / name).read_bytes()
                (target / name).write_bytes(payload)
                manifest.append({"mode":mode, "fold": fold, "file":name, "sha256":hashlib.sha256(payload).hexdigest()})
            r, rh, full = [table(origin / (v + ".csv")) for v in ("R", "R_H", "R_S")]
            human, pool = rh.loc[rh.kind.eq("H")], full.loc[full.kind.eq("S")]
            assert len(human) > 0 and len(pool) >= len(human)
            assert set(r.id) == set(rh.loc[rh.kind.eq("R"),"id"]) == set(full.loc[full.kind.eq("R"),"id"])
            control = origin / "R_S_control.csv"
            if text and control.is_file():
                synthetic = table(control).query("kind == 'S'")
            else:
                synthetic = pool.sort_values("id").sample(n=len(human), random_state=42+fold)
            assert len(synthetic) == len(human) and set(synthetic.id).issubset(pool.id)
            eval_sets = [table(target/name) for name in file_names if name.endswith(".csv")]
            if mode == "cv":
                eval_sets.append(table(final / "test.csv"))
            heldout = set().union(*(set(d.group) for d in eval_sets))
            for variant, parts in zip(EQUAL_BUDGET_VARIANTS, ((r,synthetic),(r,human,synthetic))):
                train = pd.concat(parts,ignore_index=True).sort_values("id")
                assert train.id.is_unique and set(train.group).isdisjoint(heldout)
                if audit is not None:
                    selected = audit.loc[list(train.id)]
                    assert selected.instances_proxy.gt(0).all() and selected.polygon_iou.ge(.85).all()
                    assert all(Path(p).is_file() for p in list(selected.export_image)+list(selected.export_label))
                train.to_csv(target/(variant+".csv"),index=False)
                counts = train.kind.value_counts()
                rows.append(dict(fold=fold,variant=variant,train=len(train),groups=train.group.nunique(),
                                 **{x:int(counts.get(x,0)) for x in "RHS"}))
        pd.DataFrame(rows).to_csv(dest/"plan.csv", index=False)
        write_json(dest/"protocol.json", {"seed":42,"n_splits":5,"final":mode=="final",
            "variants":list(EQUAL_BUDGET_VARIANTS),"reference_plan":str(source),"selection_seed":"42 + fold (final 42)",
            "synth_subset":"same for both variants; existing equal-size control reused when available"})
    write_json(root/"split_hashes.json",manifest)
    return root
