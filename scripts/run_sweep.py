"""Run a grid of (task, condition, seed) training runs in parallel processes.

Runs are always launched with --resume: finished runs are skipped and interrupted runs
continue from their last checkpoint, so the sweep can be re-invoked safely.

python scripts/run_sweep.py --tasks push slide --conditions ddpg her_final her_future_k4 --seeds 0 1 2 3 4 -j 20
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = {
    "ddpg": ["her.strategy=none"],
    "her_final": ["her.strategy=final"],
    # Count-based exploration baseline (paper footnote 6; best setting alpha = 1, beta = 1 cm)
    "ddpg_count": ["her.strategy=none", "count_based.enabled=true", "count_based.alpha=1.0",
                   "count_based.beta=0.01"],
    **{f"her_future_k{k}": ["her.strategy=future", f"her.k={k}"] for k in (1, 2, 4, 8, 16)},
    **{f"her_episode_k{k}": ["her.strategy=episode", f"her.k={k}"] for k in (1, 2, 4, 8, 16)},
    **{f"her_random_k{k}": ["her.strategy=random", f"her.k={k}"] for k in (1, 2, 4, 8, 16)},
}


def run_one(task, cond, seed, extra):
    log = REPO / "logs" / f"{task}_{cond}_seed{seed}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "src.training.train", "--config", f"configs/{task}.yaml",
           "--seed", str(seed), "--resume", "--set", *CONDITIONS[cond], *extra]
    t = time.time()
    with open(log, "a") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}).returncode
    status = "ok" if rc == 0 else f"FAILED rc={rc}"
    print(f"{time.strftime('%H:%M:%S')} {task}/{cond}/seed_{seed}: {status} ({(time.time()-t)/60:.1f} min)", flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", required=True, choices=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--set", nargs="*", default=[], help="extra overrides applied to every run")
    args = p.parse_args()
    # seed-major order so partial sweeps already contain matched seeds across conditions
    grid = [(t, c, s) for s, t, c in itertools.product(args.seeds, args.tasks, args.conditions)]
    print(f"{len(grid)} runs, {args.jobs} parallel", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        rcs = list(ex.map(lambda x: run_one(*x, args.set), grid))
    n_fail = sum(rc != 0 for rc in rcs)
    print(f"done: {len(rcs) - n_fail} ok, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
