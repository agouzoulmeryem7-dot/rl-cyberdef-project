"""Fusionne les graines supplémentaires (results_extra/) avec la campagne figée (results/, graines 0-4)
puis lance l'analyse.

A placer dans scripts/ puis, depuis la racine du projet :
    python scripts/merge_and_analyze_extra_seeds.py                 # graines 5 6 7 -> 8 graines au total
    python scripts/merge_and_analyze_extra_seeds.py --seeds 5 6     # si tu n'en as fait que 2

Ne modifie JAMAIS results/ : tout est écrit dans results_8seeds/ (CSV fusionnés, tables/, figures/).
Vérifie avant de fusionner : chaque graine ajoutée est complète (8 configs x 3 bruits = 24 runs)
et n'est pas déjà dans results/.
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cyberdef.analysis import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--main", default=os.path.join(ROOT, "results"))
ap.add_argument("--extra", default=os.path.join(ROOT, "results_extra"))
ap.add_argument("--out", default=os.path.join(ROOT, "results_8seeds"))
ap.add_argument("--seeds", nargs="+", type=int, default=[5, 6, 7])
args = ap.parse_args()

EV, TR = "campaign_eval.csv", "campaign_training_curves.csv"
ev_a, tr_a = pd.read_csv(os.path.join(args.main, EV)), pd.read_csv(os.path.join(args.main, TR))
ev_b, tr_b = pd.read_csv(os.path.join(args.extra, EV)), pd.read_csv(os.path.join(args.extra, TR))

# les références (aléatoire, heuristique) sont déjà dans la campagne principale : on ne les double pas
ev_b = ev_b[ev_b["kind"] == "agent"]

seeds_a = sorted(ev_a.loc[ev_a["kind"] == "agent", "seed"].unique())
seeds_b = sorted(ev_b["seed"].unique())
assert seeds_b == sorted(args.seeds), f"graines trouvées dans results_extra : {seeds_b}, attendues : {sorted(args.seeds)}"
assert not set(seeds_b) & set(seeds_a), f"graines déjà présentes dans results/ : {sorted(set(seeds_b) & set(seeds_a))}"
for s in args.seeds:
    n = ev_b[ev_b["seed"] == s].groupby(["noise", "config"]).ngroups
    assert n == 24, f"graine {s} incomplète : {n} runs sur 24 (8 configs x 3 bruits)"
print(f"Graines principales : {seeds_a} | graines ajoutées : {seeds_b} | total : {len(seeds_a) + len(seeds_b)}")

os.makedirs(args.out, exist_ok=True)
pd.concat([ev_a, ev_b], ignore_index=True).to_csv(os.path.join(args.out, EV), index=False)
pd.concat([tr_a, tr_b[tr_b["seed"].isin(args.seeds)]], ignore_index=True).to_csv(os.path.join(args.out, TR), index=False)
print(run(os.path.join(args.out, TR), os.path.join(args.out, EV), args.out))
print(f"\nTableaux : {args.out}/tables | Figures : {args.out}/figures")
