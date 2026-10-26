"""CSV progress logging plus a JSON metadata record of the run's provenance."""
import csv
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

_PACKAGES = ["torch", "numpy", "gymnasium", "gymnasium-robotics", "mujoco"]
_REPO = Path(__file__).resolve().parents[2]


def _git_info():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def source_hash():
    """Hash of all files under src/ -- identifies the code even without a git commit."""
    h = hashlib.sha1()
    for p in sorted((_REPO / "src").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run_metadata(cfg, cfg_hash):
    versions = {}
    for p in _PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "command": " ".join(sys.argv),
        "config_hash": cfg_hash,
        "seed": cfg["seed"],
        "git": _git_info(),
        "source_hash": source_hash(),
        "python": sys.version.split()[0],
        "packages": versions,
        "cpu": _cpu_name(),
        "n_cpus": os.cpu_count(),
        "hostname": platform.node(),
    }


class CSVLogger:
    def __init__(self, path, resume=False):
        self.path = Path(path)
        self.fieldnames = None
        if resume and self.path.exists():
            with open(self.path) as f:
                self.fieldnames = next(csv.reader(f), None)
        elif self.path.exists():
            self.path.unlink()

    def log(self, row):
        if self.fieldnames is None:
            self.fieldnames = list(row)
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, self.fieldnames).writeheader()
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fieldnames, extrasaction="ignore").writerow(row)

    def truncate_to_epoch(self, last_epoch):
        """On resume, drop rows logged after the checkpoint so curves have no duplicates."""
        if not self.path.exists():
            return
        with open(self.path) as f:
            rows = list(csv.DictReader(f))
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, self.fieldnames)
            w.writeheader()
            w.writerows(r for r in rows if int(r["epoch"]) <= last_epoch)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
