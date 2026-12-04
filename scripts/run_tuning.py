"""Étude 2, phase A : réglage du DQN de base (graines de validation). Reprise automatique.

3 notebooks en parallèle :  --shard 0 / 1 / 2  avec  --nshards 3
  python scripts/run_tuning.py --shard 0 --nshards 3 --dry-run          # phase A
  python scripts/run_tuning.py --grid 2 --shard 0 --nshards 3 --dry-run  # phase A2
  python scripts/run_tuning.py --shard 0 --nshards 3 --workers 4
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.tuning import GRID, GRID2, job_dir, run_tuning_job, shard, tuning_jobs

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default="configs/protocol.json")
ap.add_argument("--out", default="results/tuning")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--grid", type=int, choices=[1, 2], default=1, help="1 = phase A (12 jeux), 2 = phase A2 (4 jeux, amendement)")
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
if not 0 <= a.shard < a.nshards:
    ap.error("--shard doit être dans [0, nshards)")

names = list(GRID2) if a.grid == 2 else list(GRID)
jobs = shard(tuning_jobs(names=names), a.shard, a.nshards)
todo = [j for j in jobs if not os.path.exists(os.path.join(job_dir(a.out, *j), "done.json"))]
print(f"{len(names)} jeux d'hyperparamètres | part {a.shard + 1}/{a.nshards} : {len(jobs)} runs, {len(jobs) - len(todo)} terminés, {len(todo)} à faire")
if a.dry_run:
    for j in todo:
        print("  à faire :", *j)
    sys.exit(0)
if a.workers <= 1:
    for j in todo:
        print(run_tuning_job(*j, a.protocol, a.out), flush=True)
else:
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run_tuning_job, *j, a.protocol, a.out) for j in todo]):
            print(f.result(), flush=True)
print("Terminé.")
