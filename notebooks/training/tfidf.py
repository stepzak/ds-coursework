from pathlib import Path
import json
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from .small_data import SMALL_VARIANTS
from .text_training import classification_scores, text_bootstrap
from .text_training_data import TEXT_CONDITIONS, VARIANTS, perturb_text


def fit_tfidf(frame, seed, characters=True):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+(?:['’]\w+)*\b")
    features = words
    if characters:
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, sublinear_tf=True)
        features = FeatureUnion([("words", words), ("chars", chars)])
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    started = time.perf_counter()
    model = make_pipeline(features, classifier).fit(frame.text, frame.label)
    if classifier.n_iter_.max() >= classifier.max_iter:
        raise RuntimeError("TF-IDF: logistic regression did not converge")
    return model, time.perf_counter() - started


def read_split(path):
    frame = pd.read_csv(path, keep_default_na=False).sort_values("id").reset_index(drop=True)
    if not frame.id.is_unique or set(frame.label) != {0, 1}:
        raise ValueError(f"Invalid text split: {path.name}")
    return frame


def no_overlap(train, held_out):
    if set(train.group) & set(held_out.group):
        raise ValueError("Text training and evaluation share groups")


def evaluate(model, frame, condition, seed):
    inputs = [perturb_text(row.text, condition, seed, row.id) for row in frame.itertuples()]
    predictions = model.predict(inputs)
    probabilities = model.predict_proba(inputs)[:, 1]
    result = classification_scores(frame.label.to_numpy(), predictions, probabilities)
    ledger = frame[["id", "group", "source", "label"]].assign(
        prediction=predictions, positive_probability=probabilities)
    return result, ledger


def run_tfidf(plans, final_plans, output, textcnn_final=None):
    """Fit TF-IDF on the same frozen splits as TextCNN, without using GPU or overwriting results."""
    plans, final_plans, output = map(Path, (plans, final_plans, output))
    protocol = json.loads((plans / "protocol.json").read_text(encoding="utf-8"))
    final_protocol = json.loads((final_plans / "protocol.json").read_text(encoding="utf-8"))
    seed = protocol["seed"]
    variants = tuple(protocol["variants"])
    small_train = protocol.get("small_train")
    expected = VARIANTS if small_train is None else SMALL_VARIANTS
    if variants != expected or tuple(final_protocol["variants"]) != variants or final_protocol.get("small_train") != small_train:
        raise ValueError("TF-IDF expects the same variant list and budget for CV and final")
    if seed != final_protocol["seed"] or protocol["final"] or not final_protocol["final"]:
        raise ValueError("Expected matching CV and final text protocols")

    if output.exists():
        raise FileExistsError(output)
    rows, ledgers = [], []
    for fold in range(protocol["n_splits"]):
        folder = plans / f"fold_{fold}"
        evaluation = read_split(folder / "evaluation.csv")
        for variant in variants:
            train = read_split(folder / f"{variant}.csv")
            no_overlap(train, evaluation)
            model, seconds = fit_tfidf(train, seed + fold)
            metrics, ledger = evaluate(model, evaluation, "clean", seed)
            rows.append(dict(fold=fold, variant=variant, train_rows=len(train),
                             eval_rows=len(evaluation), fit_seconds=seconds, **metrics))
            ledgers.append(ledger.assign(fold=fold, variant=variant))
    cv = pd.DataFrame(rows)
    predictions = pd.concat(ledgers, ignore_index=True)
    if predictions.duplicated(["variant", "id"]).any() or predictions.groupby("group").fold.nunique().max() != 1:
        raise ValueError("Repeated evaluation IDs or groups across folds")
    summary = cv.groupby("variant", sort=False).agg(
        mean=("macro_f1", "mean"), sd=("macro_f1", "std"), folds=("fold", "size"),
        fit_seconds=("fit_seconds", "sum")).reset_index()

    final_seed = seed + 1000
    validation = read_split(final_plans / "inner_validation.csv")
    fits = {}
    for variant in variants:
        frame = read_split(final_plans / f"{variant}.csv")
        no_overlap(frame, validation)
        fits[variant] = (*fit_tfidf(frame, final_seed), frame)
    test = read_split(final_plans / "test.csv")
    no_overlap(validation, test)
    rows, final_ledgers = [], {}
    for variant, (model, seconds, train) in fits.items():
        no_overlap(train, test)
        size = train.kind.value_counts()
        for condition in TEXT_CONDITIONS:
            metrics, ledger = evaluate(model, test, condition, final_seed)
            if condition == "clean":
                baseline = metrics["macro_f1"]
            rows.append(dict(variant=variant, condition=condition, test_rows=len(test),
                             fit_seconds=seconds, R=size.get("R", 0), H=size.get("H", 0),
                             S=size.get("S", 0), drop_pp=100 * (baseline - metrics["macro_f1"]),
                             **metrics))
            final_ledgers[variant, condition] = ledger
    final = pd.DataFrame(rows)

    output.mkdir(parents=True, exist_ok=False)
    for variant, condition in final_ledgers:
        final_ledgers[variant, condition].to_csv(output / f"pred_{variant}_{condition}.csv", index=False)
    intervals = []
    baseline_path = output / "pred_R_clean.csv"
    for variant in variants:
        candidate = output / f"pred_{variant}_clean.csv"
        if variant != "R":
            intervals.append(dict(contrast=f"TFIDF {variant} minus TFIDF R",
                                  **text_bootstrap(baseline_path, candidate, samples=2000, seed=final_seed)))
        if textcnn_final is not None:
            reference = Path(textcnn_final) / variant / "test/clean/predictions.csv"
            intervals.append(dict(contrast=f"TFIDF {variant} minus TextCNN {variant}",
                                  **text_bootstrap(reference, candidate, samples=2000, seed=final_seed)))
    if small_train is not None:
        intervals.append(dict(contrast="TFIDF R_S minus TFIDF R_H",
                              **text_bootstrap(output / "pred_R_H_clean.csv", output / "pred_R_S_clean.csv",
                                               samples=2000, seed=final_seed)))
    for name, frame in (("cv_fold_metrics", cv), ("cv_summary", summary), ("cv_predictions", predictions),
                        ("final_test", final), ("paired_intervals", pd.DataFrame(intervals))):
        frame.to_csv(output / f"{name}.csv", index=False)
    return summary, final
