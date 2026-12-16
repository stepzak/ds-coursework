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
