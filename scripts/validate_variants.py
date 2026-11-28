"""Validation courte des 8 configurations (preuve que chaque variante fonctionne, avant la campagne).

Même code que la campagne, mais entraînement raccourci (par défaut 600 épisodes, ε décroissant en
proportion) sur 1 graine ; sortie dans results/validation_variants/ (jamais mélangée à la campagne).
Produit : un dossier par run, validation_curves.png (moyenne glissante des 8 configs) et un résumé.

  python scripts/validate_variants.py --episodes 600 --seeds 0 --workers 2
"""
import argparse
import copy
import multiprocessing as mp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cyberdef.campaign import ALL_CODES, build_jobs, collect, load_protocol, run_one  # noqa: E402


def _w(a):
    return run_one(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.json"))
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--noise", default="medium")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "validation_variants", "runs"))
    args = ap.parse_args()

    proto = copy.deepcopy(load_protocol(args.protocol))
    steps = args.episodes * 50
    proto["dqn"].update(n_episodes=args.episodes, eps_decay_steps=int(0.4 * steps), per_beta_steps=steps)
    proto["evaluation"]["n_episodes"] = 50
    jobs = build_jobs(proto, [args.noise], ALL_CODES, args.seeds)
    payload = [(n, c, s, proto, args.out, 0) for n, c, s in jobs]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(_w, payload):
            print(f"config={r['config']} seed={r['seed']} {r['status']} "
                  f"retour éval={r.get('eval_return_mean', float('nan')):.1f}", flush=True)

    res = os.path.dirname(args.out)
    tr, ev = os.path.join(res, "training_curves.csv"), os.path.join(res, "eval.csv")
    print(collect(args.out, tr, ev))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d, e = pd.read_csv(tr), pd.read_csv(ev)
    names = {"D0U0P0": "DQN de base", "D1U0P0": "Double", "D0U1P0": "Dueling", "D0U0P1": "PER",
             "D1U1P0": "Double+Dueling", "D1U0P1": "Double+PER", "D0U1P1": "Dueling+PER", "D1U1P1": "Double+Dueling+PER"}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
    for ax, code in zip(axes.ravel(), ALL_CODES):
        sub = d[d["config"] == code]
        for sd, g in sub.groupby("seed"):
            ax.plot(g["episode"], g["reward"].rolling(25, min_periods=1).mean(), lw=1.4, label=f"graine {sd}")
        ax.set_title(f"{code} : {names[code]}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("épisode d'entraînement")
    for ax in axes[:, 0]:
        ax.set_ylabel("récompense (moy. glissante 25)")
    fig.suptitle(f"Validation courte des 8 configurations ({args.episodes} épisodes, bruit {args.noise}) "
                 "— vérification du fonctionnement, PAS un résultat de l'étude")
    fig.tight_layout()
    png = os.path.join(res, "validation_curves.png")
    fig.savefig(png, dpi=130)
    summ = e[e["kind"] == "agent"].groupby("config")["return"].agg(["mean", "std", "count"]).round(1)
    summ.to_csv(os.path.join(res, "validation_summary.csv"))
    print(summ.to_string())
    print("Figure :", png)


if __name__ == "__main__":
    main()
