"""Tableau de comparaison étude 1 (lr 3e-4, 3 000 épisodes) / étude 2 (lr 1e-4, 6 000 épisodes), bruits medium et high.
Unité = la graine (les 100 épisodes d'un run sont d'abord moyennés). L'écart (étude 2 − étude 1) est NON APPARIÉ
(les runs des deux études sont indépendants) : IC 95 % par bootstrap des deux ensembles de graines.
Attention : les deux études diffèrent par le taux d'apprentissage ET le nombre d'épisodes.
  python scripts/compare_studies.py
Sorties : results/comparison/study1_vs_study2.{csv,tex}"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.stats import t_ci

ap = argparse.ArgumentParser()
ap.add_argument("--eval1", default="results_8seeds/campaign_eval.csv")
ap.add_argument("--eval2", default="results/v2/campaign_eval.csv")
ap.add_argument("--out", default="results/comparison")
ap.add_argument("--noise", nargs="+", default=["medium", "high"])
ap.add_argument("--n-boot", type=int, default=10_000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def seed_means(path):
    d = pd.read_csv(path)
    return d[d["kind"] == "agent"].groupby(["noise", "config", "seed"], as_index=False)["return"].mean(), \
        d[(d["kind"] != "agent") & (d["config"] == "restore_if_alert")].groupby("noise")["return"].mean()


s1, h1 = seed_means(a.eval1)
s2, h2 = seed_means(a.eval2)
rng = np.random.default_rng(0)
rows = []
for noise in a.noise:
    for cfg in sorted(set(s1.config) & set(s2.config)):
        x1 = s1[(s1.noise == noise) & (s1.config == cfg)]["return"].values
        x2 = s2[(s2.noise == noise) & (s2.config == cfg)]["return"].values
        m1, l1, u1 = t_ci(x1)
        m2, l2, u2 = t_ci(x2)
        boots = rng.choice(x2, (a.n_boot, len(x2))).mean(1) - rng.choice(x1, (a.n_boot, len(x1))).mean(1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append({"noise": noise, "config": cfg, "n1": len(x1), "n2": len(x2),
                     "study1_mean": m1, "study1_low": l1, "study1_high": u1,
                     "study2_mean": m2, "study2_low": l2, "study2_high": u2,
                     "diff": m2 - m1, "diff_low": lo, "diff_high": hi,
                     "heuristic": float(h2.get(noise, np.nan)),
                     "verdict": "amélioration" if lo > 0 else ("dégradation" if hi < 0 else "indistinguable")})
r = pd.DataFrame(rows)
r.to_csv(os.path.join(a.out, "study1_vs_study2.csv"), index=False)
pd.set_option("display.width", 220)
print(r[["noise", "config", "study1_mean", "study2_mean", "diff", "diff_low", "diff_high", "heuristic", "verdict"]].round(1).to_string(index=False))

with open(os.path.join(a.out, "study1_vs_study2.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{llrrrr}\n\\hline\nBruit & Config & Étude 1 & Étude 2 & Écart [IC 95 \\%] & Heuristique\\\\\n\\hline\n")
    for x in r.itertuples():
        f.write(f"{x.noise} & {x.config} & {x.study1_mean:.1f} & {x.study2_mean:.1f} & "
                f"{x.diff:+.1f} [{x.diff_low:+.1f}, {x.diff_high:+.1f}] & {x.heuristic:.1f}\\\\\n")
    f.write("\\hline\n\\end{tabular}\n")
print("Écrit dans", a.out)
