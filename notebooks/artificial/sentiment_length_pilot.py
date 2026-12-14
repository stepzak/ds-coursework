"""Length-balanced follow-up to 09_sentiment_synthetic_refinement.ipynb."""
import json
import re
from pathlib import Path

import pandas as pd

SEEDS = (42, 43, 44)
BINS = ("short", "medium", "long")
BOUNDS = {"short": (1, 8), "medium": (9, 16), "long": (17, 40)}


def length_bin(text):
    n = len(text.split())
    return BINS[0 if n <= 8 else 1 if n <= 16 else 2]


def grouped_plan(real):
    plan = []
    for (source, label), frame in real.assign(length_bin=real.text.map(length_bin)).groupby(["source", "label"]):
        exact = [50 * frame.length_bin.eq(b).mean() for b in BINS]
        quotas = list(map(int, exact))
        for i in sorted(range(3), key=lambda k: exact[k] - quotas[k], reverse=True)[:50-sum(quotas)]:
            quotas[i] += 1
        for b, q in zip(BINS, quotas):
            if q:
                plan.append(((source, int(label), b), q, frame.loc[frame.length_bin.eq(b)]))
    assert sum(n for _, n, _ in plan) == 300
    return plan


def run_length_pilot(ns, generate=False, reviewed=False, train=False):
    from training.text_training_data import normalized

    real, old, val = (ns[k] for k in ("real", "old", "validation"))
    old_sample = ns["old_sample"]
    out = ns["DATA"] / "sentiment_synthetic_refinement/v2"
    profile = ns["profile"]
    plan = grouped_plan(real)
    expected = {key: n for key, n, _ in plan}
    display = ns.get("display", print)
    display(pd.DataFrame([(*k, n) for k, n in expected.items()],
                         columns=["source", "label", "length_bin", "quota"]))
    if generate:
        from artificial.setup import make_config
        from artificial.text import TextPipeline
        from artificial.common import parse_json

        class LengthBalanced(TextPipeline):
            def plan(self, kind):
                assert kind == "text" and self.c["target_text"] == 300
                return plan

            def build_text_job(self, record, group, row, rng):
                source, label, b = group
                super().build_text_job(record, (source, label), row, rng)
                lo, hi = BOUNDS[b]
                target = min(hi, max(lo, len(row.text.split())))
                record.update(length_bin=b, words_target=target)
                domain = {"amazon": "product", "imdb": "film", "yelp": "restaurant"}[source]
                tone = "positive" if label else "negative"
                extra = (
                    "For very short text, a fragment is enough. Express a clear opinion."
                    if b == "short" else
                    "A specific detail is enough. Use everyday language, not a marketing voice."
                )
                if record["scenario"] == "edge":
                    extra += " A natural negation or one contrasting detail is welcome if the overall opinion stays clear."
                record["prompt"] = (
                    f"Write one original English {domain} review overall {tone}. "
                    f"Aim for {target} words. HARD WORD LIMIT {lo}-{hi}. "
                    f"Focus on {record['variation']['topic']}. {extra} "
                    "Do not use the word honestly or generic lead-ins. "
                    'Output JSON only, with one key "text".'
                )

            def llm(self, role, prompt, seed, image=None):
                answer = super().llm(role, prompt, seed, image)
                if role == "generator":
                    lo, hi = map(int, re.search(r"HARD WORD LIMIT (\d+)-(\d+)", prompt).groups())
                    data = parse_json(answer)
                    text = data["text"]
                    if not isinstance(text, str) or not lo <= len(text.split()) <= hi:
                        raise ValueError(f"length_quota_{lo}_{hi}")
                return answer

        cfg = make_config(out)
        cfg.update(target_text=300, text_prompt_version="sentiment-length-v2", attempt_factor=9)
        prior_cfg = json.loads((ns["DATA"] / "experiments/text/baseline.json").read_text(encoding="utf-8"))["settings"]
        for role in ("generator", "validator"):
            assert all(cfg[role].get(k) == prior_cfg[role].get(k) for k in ("engine", "model"))
        pipe = LengthBalanced(cfg)
        # Existing pipeline also checks the real source corpus for duplicates.
        pipe.raw_reviews.extend(old.text.tolist())
        earlier = out.parent / "v1/text_accepted.csv"
        if earlier.is_file():
            pipe.raw_reviews.extend(ns["load_csv"](earlier).text.tolist())
        print(pipe.run("text", count=300, max_batches=100))

    path = out / "text_accepted.csv"
    if not path.is_file():
        return {"ready": False, "detail": "No generated data"}
    accepted = ns["load_csv"](path)
    if accepted.empty or "length_bin" not in accepted:
        return {"ready": False, "detail": "Empty batch"}
    counts = accepted.groupby(["source", "label", "length_bin"]).size().to_dict()
    if counts != expected:
        return {"ready": False, "detail": f"Only {len(accepted)} of 300 passed all quotas"}
    assert accepted.id.is_unique and accepted.status.eq("accepted").all()
    assert accepted.text.map(length_bin).equals(accepted.length_bin)
    assert accepted.text.str.split().str.len().le(40).all()
    earlier = out.parent / "v1/text_accepted.csv"
    seen = pd.concat([real.text, old.text, val.text] + (
        [ns["load_csv"](earlier).text] if earlier.is_file() else []), ignore_index=True)
    names = accepted.text.map(normalized)
    assert names.is_unique and not names.eq("").any() and set(names).isdisjoint(seen.map(normalized))
    fresh = accepted.assign(id="refine_v2_" + accepted.id.astype(str), kind="S")
    fresh["group"] = fresh.id
    fresh = fresh[ns["KEYS"]]
    report = pd.DataFrame({"Real train": profile(real), "Old 300": profile(old_sample),
                           "Length-matched 300": profile(fresh)}).T
    display(report.round(2))
    report.to_csv(out / "style_summary.csv")
    if not train:
        return {"ready": True, "detail": "All 18 quota and duplicate checks passed"}
    if not reviewed:
        raise RuntimeError("Review fresh examples before training")

    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score
    from training.text_training import train_text, evaluate_text
    from training.text_training_data import vocabulary

    split = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    a, b = next(split.split(val, val.label, val.group))
    dev, evaluation = val.iloc[a], val.iloc[b]
    assert set(dev.group).isdisjoint(evaluation.group)
    config = json.loads((ns["ROOT"] / "configs/text_training.json").read_text(encoding="utf-8"))
    config["epochs"] = 8
    vocab = vocabulary(real.text, config["maximum_vocabulary"], config["minimum_word_count"])
    rows = []
    for seed in SEEDS:
        repeats = pd.concat([part.sort_values("id").sample(50, random_state=seed)
                             for _, part in real.groupby(["source", "label"])], ignore_index=True)
        repeats["id"] = "repeat_" + repeats.id
        # The real-only control has no extra information, just 300 extra presentations.
        for variant, additions in (("real_only", repeats), ("old_300", old_sample), ("length_matched_300", fresh)):
            dataset = pd.concat([real, additions], ignore_index=True)
            assert len(dataset) == 2380 and dataset.id.is_unique and set(dataset.group).isdisjoint(val.group)
            folder = out / "plans" / str(seed) / variant
            folder.mkdir(parents=True, exist_ok=True)
            for filename, frame in (("R_S.csv", dataset), ("inner_validation.csv", dev)):
                p = folder / filename
                if p.exists():
                    assert ns["load_csv"](p).equals(frame.reset_index(drop=True))
                else:
                    frame.to_csv(p, index=False, mode="x")
            vpath = folder / "vocabulary.json"
            if vpath.exists():
                assert json.loads(vpath.read_text(encoding="utf-8")) == vocab
            else:
                with vpath.open("x", encoding="utf-8") as file:
                    json.dump(vocab, file, ensure_ascii=False)
            destination = out / "training" / str(seed) / variant
            print(f"Seed {seed}: {variant}", flush=True)
            best = train_text(config, folder, "R_S", destination, seed=seed, resume=True)
            outcome = evaluate_text(best, evaluation, destination / "evaluation", seed=42)
            pred = ns["load_csv"](destination / "evaluation/predictions.csv")
            f0, f1 = f1_score(pred.label, pred.prediction, labels=[0, 1], average=None, zero_division=0)
            exp = json.loads((destination / "experiment.json").read_text(encoding="utf-8"))
            rows.append(dict(seed=seed, variant=variant, eval_rows=len(evaluation),
                             macro_f1=outcome["macro_f1"], f1_negative=f0, f1_positive=f1,
                             steps=exp["resources"]["optimizer_steps"]))
    table = pd.DataFrame(rows)
    assert len(table) == 9 and table.steps.nunique() == 1
    table.to_csv(out / "comparison.csv", index=False)
    display(table)
    return {"ready": True, "detail": "All nine training and evaluation runs complete"}
