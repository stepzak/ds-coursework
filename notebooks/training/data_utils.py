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
