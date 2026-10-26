"""Short end-to-end run (a few thousand env steps): checks for NaNs, replay sanity, and logging.

python scripts/smoke_test.py [--config configs/push.yaml]
"""
import argparse
import csv
import math
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train import Trainer  # noqa: E402
from src.utils.config import load_config  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/reach.yaml")
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--cycles", type=int, default=5)
args = p.parse_args()

cfg = load_config(args.config, [f"epochs={args.epochs}", f"cycles_per_epoch={args.cycles}",
                                "eval.n_episodes=16", "checkpoint_every=1"])
out = Path(tempfile.mkdtemp(prefix="her_smoke_"))
try:
    trainer = Trainer(cfg, out / "run")
    trainer.train()
    rows = list(csv.DictReader(open(out / "run" / "progress.csv")))
    steps = int(rows[-1]["env_steps"])
    print(f"\n{len(rows)} epochs, {steps} env steps")
    for r in rows:
        for k, v in r.items():
            if v not in ("", None):
                assert math.isfinite(float(v)), f"non-finite {k}={v}"
    r = rows[-1]
    assert int(r["replay/transitions"]) == steps, "every collected transition must be in replay"
    assert abs(float(r["train/her_frac"]) - trainer.buffer.relabel_p) < 0.05
    assert -1.0 <= float(r["train/batch_r"]) <= 0.0
    assert abs(float(r["train/random_action_frac"]) - cfg["random_eps"]) < 0.05
    print({k: r[k] for k in ("test/success_rate", "train/critic_loss", "train/q", "train/her_frac",
                             "train/batch_r", "norm/o_std_min")})
    print("SMOKE TEST PASSED")
finally:
    shutil.rmtree(out)
