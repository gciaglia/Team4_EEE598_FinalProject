# HER reproduction (DDPG vs DDPG+HER on Fetch)

A modern PyTorch reproduction of **Hindsight Experience Replay** (Andrychowicz et al., NeurIPS 2017)
on Gymnasium-Robotics Fetch tasks. It keeps the paper's algorithm, sparse rewards, goal relabelling,
network sizes, schedule and hyperparameters. Every difference from the 2017 setup is listed in
[REPRODUCTION_LOG.md](REPRODUCTION_LOG.md).

**Status:** complete. 45 main runs and 70 Push ablation runs, all 5 seeds, plus the follow-up experiments in REPORT.md. Results and the reproduced / not
reproduced verdicts are in [REPORT.md](REPORT.md).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest            # 43 unit tests
.venv/bin/python scripts/smoke_test.py # ~10 s end-to-end check on FetchReach
```

`mujoco` must be `<3.4` for gymnasium-robotics 1.4.2 (pinned). Use `requirements.lock.txt` for the
exact environment.

## Training

One run:

```bash
.venv/bin/python -m src.training.train --config configs/push.yaml --seed 0                         # HER future k=4 (default)
.venv/bin/python -m src.training.train --config configs/push.yaml --seed 0 --set her.strategy=final
.venv/bin/python -m src.training.train --config configs/push.yaml --seed 0 --set her.strategy=none  # vanilla DDPG
```

Add `--resume` to continue from the last checkpoint (saved every 10 epochs, including the replay
buffer and all RNG streams). Results go to `results/raw/<task>/<condition>/seed_<s>/`, which holds
`progress.csv`, `config.yaml`, `metadata.json`, `best_model.pt` and `final_model.pt`.

Sweeps run as parallel single-thread processes, and re-running them is safe:

```bash
JOBS=20 scripts/run_baseline.sh   # DDPG,            push/slide/pick_place x 5 seeds
JOBS=20 scripts/run_her.sh        # HER final + future k=4
JOBS=20 scripts/run_ablation.sh   # final vs future k in {1,2,4,8,16} (Push by default; TASKS="push slide")
scripts/run_ablation_episode_random.sh  # episode and random, k in {1,2,4,8,16} (Push)
scripts/run_count_based.sh        # DDPG + count-based exploration (footnote 6)
```

A full 200-epoch run is about 8M environment steps and takes roughly 1.5–2 h on one core.

## Results

```bash
.venv/bin/python scripts/make_plots.py                                     # figures/ + results/summary/
MUJOCO_GL=egl .venv/bin/python scripts/record_video.py --run results/raw/push/her_future_k4/seed_0
.venv/bin/python -m src.evaluation.evaluate --run results/raw/push/her_future_k4/seed_0 --episodes 200
```

| Output | Content |
|---|---|
| `figures/R1_ddpg_vs_her.png` | Fig. 3 analogue: DDPG vs HER(final) vs HER(future, k=4), paper success thresholds |
| `figures/R1b_*.png` | same with the env-native 5 cm threshold |
| `figures/R2_strategy_ablation_<task>.png` | Fig. 6 analogue: final, future, episode and random vs k |
| `figures/R3_time_to_threshold.png` | env steps and wall-clock time to reach 50 / 80 / 90 % success |
| `figures/R0_bitflip.png`, `R4`–`R7` | bit-flipping (Fig. 1), Slide follow-up, shaped rewards (Fig. 5), single goal (Fig. 4), Pick-and-place demo state |
| `results/summary/summary.{csv,md}` | Table R1: final mean ± std, best mean, AUC, runtime per task/condition |
| `figures/videos/*.gif` | rollouts of trained policies |

## Layout

```
configs/      paper_ddpg.yaml (paper hyperparameters) + per-task overrides
src/envs/     factory.py: Fetch adapter (env compute_reward, pre-solved goal discarding, paper-threshold metric)
src/agents/   networks.py (3x64 actor/critic), ddpg.py (update, target clipping, Polyak, exploration)
src/replay/   her_buffer.py (episodic FIFO buffer, sampling-time relabelling), strategies.py (final/future/episode/random)
src/training/ train.py (Algorithm 1 loop, checkpoints, logging), rollout.py (lock-step batched rollouts)
src/evaluation/ evaluate.py (deterministic target-policy evaluation on method-independent goals)
src/exploration/ count_based.py (α/√N visit-count bonus over box − goal cells)
src/utils/    config, normalizer, logger, seeding
scripts/      smoke test, sweep launchers, plotting, video recording
tests/        unit tests for HER and DDPG mechanics
```
