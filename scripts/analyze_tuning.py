"""Classe les jeux d'hyperparamètres (graines de validation) et applique le critère FIXÉ À L'AVANCE :
score d'un jeu = moyenne, sur les 2 bruits, de (retour moyen − retour du témoin « ref ») / |retour du témoin|.
Le gagnant est le meilleur score s'il dépasse la marge de 5 % (MARGIN) ; sinon on garde « ref ». Sortie : results/tuning/ranking.csv
  python scripts/analyze_tuning.py"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.stats import t_ci
from cyberdef.tuning import GRID, TUNING_NOISES, TUNING_SEEDS

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/tuning")
a = ap.parse_args()
MARGIN = 0.05                      # amélioration minimale exigée (évite de choisir un jeu au hasard avec 3 graines)
fs = glob.glob(os.path.join(a.root, "*", "*", "seed_*", "eval.csv"))
if not fs:
    sys.exit("Aucun résultat de réglage trouvé.")
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
ps = d.groupby(["noise", "name", "seed"], as_index=False)["return"].mean()
rows, ref = [], {}
for noise in TUNING_NOISES:
    g = ps[(ps.noise == noise) & (ps.name == "ref")]["return"]
    ref[noise] = g.mean() if len(g) else np.nan
for name in GRID:
    row = {"name": name, "overrides": str(GRID[name])}
    scores, complete = [], True
    for noise in TUNING_NOISES:
        v = ps[(ps.noise == noise) & (ps.name == name)]["return"].values
        complete &= len(v) == len(TUNING_SEEDS)
        if len(v) >= 2:
            m, lo, hi = t_ci(v)
        else:
            m, lo, hi = (float(v[0]) if len(v) else np.nan), np.nan, np.nan
        row.update({f"{noise}_mean": m, f"{noise}_ci_low": lo, f"{noise}_ci_high": hi, f"{noise}_n": len(v)})
        scores.append((m - ref[noise]) / abs(ref[noise]))
    row["score"] = float(np.mean(scores)) if complete else np.nan
    row["complet"] = complete
    rows.append(row)
r = pd.DataFrame(rows).sort_values("score", ascending=False, na_position="last")
r.to_csv(os.path.join(a.root, "ranking.csv"), index=False)
pd.set_option("display.width", 200)
print(r[["name", "medium_mean", "high_mean", "score", "complet"]].to_string(index=False))
ok = r[r.complet & r.score.notna()]
if ok.empty:
    sys.exit("Aucun jeu complet : attendre la fin des runs.")
best = ok.iloc[0]
winner = best["name"] if best["score"] > MARGIN else "ref"
print(f"\nGagnant selon le critère fixé : {winner} (meilleur score {best['score']:.3f} ; marge exigée {MARGIN}).")
with open(os.path.join(a.root, "winner.txt"), "w") as f:
    f.write(winner)
