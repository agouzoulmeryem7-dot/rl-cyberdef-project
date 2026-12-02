"""Expériences secondaires 2 (démarrage guidé) et 4 (alertes en retard). Reprise automatique.

  python scripts/run_secondary.py --exp warmstart --workers 4 --dry-run
  python scripts/run_secondary.py --exp warmstart --workers 4
  python scripts/run_secondary.py --exp delay --workers 4
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.secondary import baselines_delay, job_dir, jobs_for, run_secondary_job

ap = argparse.ArgumentParser()
ap.add_argument("--exp", choices=["warmstart", "delay"], required=True)
ap.add_argument("--protocol", default="configs/protocol.json")
ap.add_argument("--out", default="results/secondary")
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

jobs = jobs_for(a.exp)
todo = [j for j in jobs if not os.path.exists(os.path.join(job_dir(a.out, j["exp"], j["noise"], j["code"], j["tag"], j["seed"]), "done.json"))]
print(f"{len(jobs)} runs, {len(jobs) - len(todo)} déjà terminés, {len(todo)} à faire")
if a.dry_run:
    for j in todo:
        print("  à faire :", j["noise"], j["code"], j["tag"], "graine", j["seed"])
    sys.exit(0)
if a.exp == "delay":
    baselines_delay(a.protocol, a.out)
    print("références avec retard écrites")
if a.workers <= 1:
    for j in todo:
        print(run_secondary_job(j, a.protocol, a.out), flush=True)
else:
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run_secondary_job, j, a.protocol, a.out) for j in todo]):
            print(f.result(), flush=True)
print("Terminé.")
