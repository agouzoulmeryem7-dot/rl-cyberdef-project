"""Que font les agents appris, comparés à l'heuristique « restaurer si alerte » ? (analyse qualitative)

Pour chaque (bruit, configuration, graine), recharge model.pt, rejoue l'évaluation (ε = 0, graines 200000+) et compte
les actions : ne rien faire, restaurer un hôte infecté / sain, isoler, patcher, + accord avec l'heuristique et alertes
ignorées. Unité statistique = la graine (moyenne des épisodes d'un run), IC 95 % de Student sur les graines.

  python scripts/analyze_actions.py --root results/v2/campaign --name v2 --noise medium high
  python scripts/analyze_actions.py --root results/campaign   --name v1 --noise medium high   (étude 1)
Sorties : results/qualitative/<name>/actions_by_config.csv et actions_<bruit>.png"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.baselines import RestoreIfAlert
from cyberdef.env import EnvConfig
from cyberdef.qualitative import COUNT_KEYS, profile_policy
from cyberdef.stats import t_ci

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/v2/campaign")
ap.add_argument("--name", default="v2")
ap.add_argument("--noise", nargs="+", default=["medium", "high"])
ap.add_argument("--configs", nargs="+", default=["D0U0P0", "D0U1P0", "D0U0P1", "D1U1P1"])
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--seed-base", type=int, default=200_000)
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join("results", "qualitative", a.name)
os.makedirs(out, exist_ok=True)

METRICS = list(COUNT_KEYS) + ["agree_frac", "ignored_alert_frac", "mean_infected", "return", "availability", "final_infected_frac"]


def load_agent(path, seed):
    from cyberdef.dqn import DQNAgent          # import tardif : PyTorch n'est requis que pour recharger un modèle
    return DQNAgent.from_checkpoint(path, seed=seed)


rows = []
for noise in a.noise:
    cfg = EnvConfig().with_noise(noise)
    h = pd.DataFrame(profile_policy(cfg, RestoreIfAlert(cfg.n_hosts), a.seed_base, a.episodes))
    rows.append({"noise": noise, "config": "heuristique", "n_seeds": 0, **{m: h[m].mean() for m in METRICS},
                 **{m + "_ci_low": np.nan for m in METRICS}, **{m + "_ci_high": np.nan for m in METRICS}})
    for code in a.configs:
        paths = sorted(glob.glob(os.path.join(a.root, noise, code, "seed_*", "model.pt")))
        if not paths:
            print(f"[{noise}] {code} : aucun model.pt dans {a.root}")
            continue
        per_seed = []
        for p in paths:
            seed = int(re.search(r"seed_(\d+)", p).group(1))
            pol = load_agent(p, seed).greedy_policy()
            d = pd.DataFrame(profile_policy(cfg, pol, a.seed_base, a.episodes))
            per_seed.append({m: d[m].mean() for m in METRICS})      # une valeur par graine
            print(f"[{noise}] {code} graine {seed} : retour {per_seed[-1]['return']:.1f}", flush=True)
        ps = pd.DataFrame(per_seed)
        row = {"noise": noise, "config": code, "n_seeds": len(ps)}
        for m in METRICS:
            v = ps[m].dropna().values
            mean, lo, hi = t_ci(v) if len(v) >= 2 else (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
            row.update({m: mean, m + "_ci_low": lo, m + "_ci_high": hi})
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(out, "actions_by_config.csv"), index=False)
show = ["noise", "config", "n_seeds", "noop", "restore_infected", "restore_healthy", "isolate_infected", "isolate_healthy",
        "patch", "agree_frac", "ignored_alert_frac", "mean_infected", "return"]
pd.set_option("display.width", 220)
print(res[show].round(2).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parts = [("noop", "ne rien faire"), ("restore_infected", "restaurer (infecté)"), ("restore_healthy", "restaurer (sain, à tort)"),
         ("isolate_infected", "isoler (infecté)"), ("isolate_healthy", "isoler (sain, à tort)"), ("patch", "patcher")]
for noise in a.noise:
    d = res[res.noise == noise]
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(d))
    for key, label in parts:
        ax.bar(d["config"], d[key].values, bottom=bottom, label=label)
        bottom += d[key].fillna(0).values
    ax.set_ylabel("actions par épisode (50 pas)")
    ax.set_title(f"Comportement des politiques, bruit {noise} ({a.name})")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"actions_{noise}.png"), dpi=150)
    plt.close(fig)
print("Écrit dans", out)
