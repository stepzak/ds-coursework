import importlib.metadata
import platform
import sys
import threading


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


def merge_equal_budget_results(kind, root, old, destination=None):
    """Combine stored results from the original and additional series."""
    from pathlib import Path
    import pandas as pd
    from .data_utils import EQUAL_BUDGET_VARIANTS, write_json

    root, old = Path(root), Path(old)
    dest = Path(destination) if destination is not None else root / "report"
    dest.mkdir(parents=True, exist_ok=True)
    original_variants = ("R", "R_H", "R_S", "R_H_S")

    def table(path):
        return pd.read_csv(path, keep_default_na=False)
    cv = table(root/"cv/cv_summary.csv")
    final = table(root/"final/test_summary.csv")
    expected = 5 if kind=="text" else 7
    assert set(cv.variant)==set(EQUAL_BUDGET_VARIANTS) and cv.folds.eq(5).all() and cv.complete.eq(True).all()
    assert set(final.variant)==set(EQUAL_BUDGET_VARIANTS) and final.groupby("variant").condition.nunique().eq(expected).all()
    for rel in ("cv/cv_summary.csv","cv/fold_metrics.csv","final/test_summary.csv"):
        prior = table(old/rel)
        prior = prior.loc[prior.variant.isin(original_variants)].assign(provenance="existing")
        fresh = table(root/rel).assign(provenance="new")
        merged = pd.concat([prior,fresh],ignore_index=True)
        assert set(merged.variant)==set(original_variants+EQUAL_BUDGET_VARIANTS)
        merged.to_csv(dest/Path(rel).name,index=False)
    metric = "macro_f1" if kind=="text" else "miou"
    rows = []
    for group in ("cv/fold_0","cv/fold_1","cv/fold_2","cv/fold_3","cv/fold_4","final"):
        for v in EQUAL_BUDGET_VARIANTS:
            hist = root/group/v/("history.csv" if kind=="text" else "results.csv")
            assert hist.exists(), hist
            f = table(hist)
            assert len(f)==20, (hist,len(f))
            f.columns=f.columns.str.strip()
            rows.append(f.assign(variant=v,split=group))
    pd.concat(rows,ignore_index=True).to_csv(dest/"new_epoch_history.csv",index=False)
    ints = []
    if kind == "text":
        from .text.cnn import text_bootstrap as paired
        pred = "predictions.csv"
    else:
        from .pets.segmentation import paired_bootstrap as paired
        pred = "per_image.csv"
    for base,new in (("R","R_S_equal"),("R_H","R_S_equal"),("R","R_H_S_equal"),("R_H","R_H_S_equal"),("R_S","R_S_equal"),("R_H_S","R_H_S_equal"),("R_S_equal","R_H_S_equal")):
        refroot = root if base in EQUAL_BUDGET_VARIANTS else old
        a = refroot/"final"/base/"test/clean"/pred
        b = root/"final"/new/"test/clean"/pred
        assert a.is_file() and b.is_file()
        ints.append({"reference":base,"candidate":new,**paired(a,b,samples=2000,seed=1042)})
    write_json(dest/"new_paired_intervals.json",ints)
    print(cv.to_string(index=False),flush=True)
    print(final.loc[final.condition.eq("clean"),["variant","R","H","S",metric]].to_string(index=False),flush=True)


    return dest
