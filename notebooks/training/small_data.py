"""Shared sampling rules for the low-data enrichment series."""

import pandas as pd


SMALL_VARIANTS = ("R", "R_H", "R_S", "R_H_S")


def small_real(train, budget, seed):
    if budget is None:
        return train
    parts = list(train.groupby("stratum", sort=True))
    if not len(parts) <= budget <= len(train):
        raise ValueError(f"Small R budget {budget} must be between {len(parts)} and {len(train)}")
    # Keep every original stratum; apportion the remaining places by available rows.
    remaining = budget - len(parts)
    capacities = [len(part) - 1 for _, part in parts]
    total = sum(capacities)
    quotas = [remaining * capacity / total if total else 0 for capacity in capacities]
    counts = [1 + int(quota) for quota in quotas]
    order = sorted(range(len(parts)), key=lambda i: (-(quotas[i] % 1), i))
    for i in order[:budget - sum(counts)]:
        counts[i] += 1
    return pd.concat([part.sort_values("id").sample(n=n, random_state=seed + i)
                      for i, ((_, part), n) in enumerate(zip(parts, counts, strict=True))])


def small_variants(train, extras, classes, seed):
    # The published H and S batches are independent of R. Do not silently use
    # derived rows whose exact parents may have been left out of the small R.
    independent = extras.loc[extras.parents.map(len).eq(0)]
    human = independent.loc[independent.kind.eq("H")]
    synthetic = independent.loc[independent.kind.eq("S")]
    if human.empty or synthetic.empty:
        raise ValueError("Small series needs eligible independent H and S rows")
    sample = []
    for i, (label, count) in enumerate(classes(human).value_counts().sort_index().items()):
        pool = synthetic.loc[classes(synthetic).eq(label)].sort_values("id")
        if len(pool) < count:
            raise ValueError(f"Small S class {label}: need {count}, have {len(pool)}")
        sample.append(pool.sample(n=count, random_state=seed + i))
    control = pd.concat(sample)
    return {"R": train, "R_H": pd.concat([train, human]), "R_S": pd.concat([train, control]),
            "R_H_S": pd.concat([train, human, control])}
