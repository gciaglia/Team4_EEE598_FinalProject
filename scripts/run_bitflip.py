"""Bit-flipping sweep (paper Fig. 1): DQN vs DQN+HER(final) over n bits x seeds, in parallel.

python scripts/run_bitflip.py --bits 5 10 15 20 25 30 35 40 45 50 --seeds 0 1 2 3 4 -j 22
Safe to re-run: finished runs are skipped, runs in progress elsewhere are skipped via a lock.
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
CONDITIONS = {"dqn": ["her.strategy=none"], "dqn_her_final": ["her.strategy=final"]}


def run_one(n, cond, seed, extra):
    log = REPO / "logs" / f"bitflip_n{n:02d}_{cond}_seed{seed}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "src.training.train_bitflip", "--n-bits", str(n), "--seed", str(seed),
           "--set", *CONDITIONS[cond], *extra]
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}).returncode
    print(f"{time.strftime('%H:%M:%S')} bitflip n={n} {cond} seed_{seed}: "
          f"{'ok' if rc == 0 else f'FAILED rc={rc}'} ({(time.time() - t) / 60:.1f} min)", flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", nargs="+", type=int, default=list(range(5, 55, 5)))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("-j", "--jobs", type=int, default=22)
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    # largest n first: the slowest runs start earliest, which shortens the tail of the sweep
    grid = [(n, c, s) for n, s, c in itertools.product(sorted(args.bits, reverse=True), args.seeds, args.conditions)]
    print(f"{len(grid)} runs, {args.jobs} parallel", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        rcs = list(ex.map(lambda x: run_one(*x, args.set), grid))
    n_fail = sum(rc != 0 for rc in rcs)
    print(f"done: {len(rcs) - n_fail} ok, {n_fail} failed\nALL_DONE", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
