"""Analyse des expériences secondaires. Unité statistique = la graine d'entraînement (on moyenne d'abord
les 100 épisodes d'évaluation d'un run). Lit results/campaign/ (référence « froide »), results/secondary/.
  python scripts/analyze_secondary.py
Sorties : results/secondary/tables/*.csv et summary_secondary.txt. Aucune conclusion n'est écrite ici :
c'est à vous de l'interpréter, avec les intervalles.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.stats import bootstrap_ci, t_ci

ap = argparse.ArgumentParser()
ap.add_argument("--campaign", default="results/campaign")
ap.add_argument("--secondary", default="results/secondary")
a = ap.parse_args()
OUT = os.path.join(a.secondary, "tables")
os.makedirs(OUT, exist_ok=True)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def read_all(pattern):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def per_seed(df, keys):
    """Une valeur par graine : moyenne des épisodes d'évaluation du run."""
    return df.groupby(keys + ["seed"], as_index=False)["return"].mean()


def fmt(v):
    m, lo, hi = t_ci(v)
    return f"{m:8.1f} [{lo:8.1f}, {hi:8.1f}] (n={len(v)})"


cold = read_all(os.path.join(a.campaign, "*", "D*U*P*", "seed_*", "eval.csv"))
base = read_all(os.path.join(a.campaign, "baselines", "eval.csv"))
heur = {}
if not base.empty:
    for noise, g in base[base["config"] == "restore_if_alert"].groupby("noise"):
        heur[noise] = float(g["return"].mean())

# ---- 1. décalage de bruit
f = os.path.join(a.secondary, "shift", "shift_eval.csv")
if os.path.exists(f):
    d = pd.read_csv(f)
    ps = per_seed(d, ["config", "train_noise", "eval_noise"])
    rows = []
    for (tn, en), g in ps.groupby(["train_noise", "eval_noise"]):
        for scope, gg in (("D0U0P0", g[g.config == "D0U0P0"]), ("D1U1P1", g[g.config == "D1U1P1"]), ("8 configs", g)):
            m, lo, hi = t_ci(gg["return"].values)
            rows.append({"train_noise": tn, "eval_noise": en, "portee": scope, "mean": m, "ci_low": lo, "ci_high": hi,
                         "n_runs": len(gg), "heuristique": heur.get(en, np.nan)})
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(OUT, "shift_matrix.csv"), index=False)
    say("=== Expérience 1 : décalage de bruit (retour moyen, IC95 % Student sur les runs ; ligne = bruit d'entraînement)")
    for scope in ("D0U0P0", "D1U1P1", "8 configs"):
        say(f"-- {scope}")
        for tn in ("low", "medium", "high"):
            cells = []
            for en in ("low", "medium", "high"):
                r = t1[(t1.train_noise == tn) & (t1.eval_noise == en) & (t1.portee == scope)]
                cells.append(f"éval {en}: {r['mean'].iloc[0]:7.1f}" if len(r) else f"éval {en}: n/a")
            say(f"   entraîné {tn:6s} | " + " | ".join(cells))
    say("   heuristique : " + ", ".join(f"{k}: {v:.1f}" for k, v in heur.items()))
else:
    say("Expérience 1 : shift_eval.csv absent (lancer scripts/run_secondary_shift.py).")

# ---- 2. démarrage guidé
warm = read_all(os.path.join(a.secondary, "warmstart", "*", "seed_*", "eval.csv"))
if not warm.empty and not cold.empty:
    rows = []
    say("\n=== Expérience 2 : démarrage guidé (chaud − froid, apparié par graine ; >0 = le démarrage guidé aide)")
    for (noise, code), g in warm.groupby(["noise", "config"]):
        w = per_seed(g, []).set_index("seed")["return"]
        c = per_seed(cold[(cold.noise == noise) & (cold.config == code)], []).set_index("seed")["return"]
        seeds = sorted(set(w.index) & set(c.index))
        diff = (w.loc[seeds] - c.loc[seeds]).values
        m, lo, hi = t_ci(diff)
        bm, blo, bhi = bootstrap_ci(diff)
        rows.append({"noise": noise, "config": code, "chaud": w.loc[seeds].mean(), "froid": c.loc[seeds].mean(),
                     "diff": m, "t_low": lo, "t_high": hi, "boot_low": blo, "boot_high": bhi, "n": len(seeds),
                     "heuristique": heur.get(noise, np.nan)})
        say(f"{noise:6s} {code}: chaud {w.loc[seeds].mean():7.1f} | froid {c.loc[seeds].mean():7.1f} | "
            f"diff {m:6.1f} [{lo:6.1f}, {hi:6.1f}] | heuristique {heur.get(noise, float('nan')):.1f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "warmstart_effect.csv"), index=False)
else:
    say("\nExpérience 2 : résultats absents.")

# ---- 4. alertes en retard
dl = read_all(os.path.join(a.secondary, "delay", "*", "seed_*", "eval.csv"))
bd = os.path.join(a.secondary, "delay", "baselines_delay.csv")
if not dl.empty and os.path.exists(bd):
    bl = pd.read_csv(bd)
    k0 = cold[(cold.noise == "medium") & (cold.config.isin(["D0U0P0", "D1U1P1"]))].copy()
    k0["tag"] = "k0"
    allr = pd.concat([dl, k0], ignore_index=True)
    rows = []
    say("\n=== Expérience 4 : alertes en retard (bruit medium ; retour moyen, IC95 % sur 5 graines)")
    for k in ("k0", "k1", "k3"):
        h = bl[(bl.tag == k) & (bl.config == "restore_if_alert")]["return"].mean()
        r_ = bl[(bl.tag == k) & (bl.config == "random")]["return"].mean()
        for code in ("D0U0P0", "D1U1P1"):
            v = per_seed(allr[(allr.tag == k) & (allr.config == code)], [])["return"].values
            m, lo, hi = t_ci(v)
            rows.append({"retard": k, "config": code, "mean": m, "ci_low": lo, "ci_high": hi, "n": len(v),
                         "heuristique": h, "aleatoire": r_})
            say(f"retard {k}: {code} {fmt(v)} | heuristique {h:7.1f} | aléatoire {r_:7.1f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "delay_effect.csv"), index=False)
else:
    say("\nExpérience 4 : résultats absents.")

with open(os.path.join(OUT, "summary_secondary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
