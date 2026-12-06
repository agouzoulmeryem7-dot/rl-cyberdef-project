"""Figures des expériences secondaires, à partir de results/secondary/tables/ (écrits par analyze_secondary.py).
  python scripts/plot_secondary.py
Sorties : results/secondary/figures/{shift_heatmap,warmstart_effect,delay_effect}.png"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/secondary")
a = ap.parse_args()
T, F = os.path.join(a.root, "tables"), os.path.join(a.root, "figures")
os.makedirs(F, exist_ok=True)
NOISES = ["low", "medium", "high"]

# ---- 1. décalage de bruit : cartes de chaleur (lignes = bruit d'entraînement, colonnes = bruit d'évaluation)
p = os.path.join(T, "shift_matrix.csv")
if os.path.exists(p):
    d = pd.read_csv(p)
    scopes = [s for s in ("D0U0P0", "D1U1P1", "8 configs") if s in set(d.portee)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(5.2 * len(scopes), 4.6), squeeze=False, gridspec_kw={"wspace": 0.45})
    heur = d.drop_duplicates("eval_noise").set_index("eval_noise")["heuristique"]
    vmin, vmax = d["mean"].min(), d["mean"].max()
    for ax, s in zip(axes[0], scopes):
        m = d[d.portee == s].pivot(index="train_noise", columns="eval_noise", values="mean").reindex(index=NOISES, columns=NOISES)
        im = ax.imshow(m.values, cmap="RdYlGn", vmin=vmin, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m.values[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3), [f"{n}\n(heur. {heur[n]:.0f})" for n in NOISES], fontsize=8)
        ax.set_yticks(range(3), NOISES)
        ax.set_xlabel("bruit à l'évaluation")
        if ax is axes[0][0]:
            ax.set_ylabel("bruit à l'entraînement")
        ax.set_title(s, fontsize=10)
    fig.suptitle("Décalage de bruit : retour moyen (diagonale en gras = pas de décalage ; plus vert = meilleur)", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="retour moyen")
    fig.savefig(os.path.join(F, "shift_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

# ---- 2. démarrage guidé : différence chaud − froid avec IC 95 %
p = os.path.join(T, "warmstart_effect.csv")
if os.path.exists(p):
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = [f"{r.noise}\n{r.config}" for r in d.itertuples()]
    y = np.arange(len(d))
    ax.errorbar(d["diff"], y, xerr=[d["diff"] - d["t_low"], d["t_high"] - d["diff"]], fmt="o", capsize=4)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("chaud − froid (retour) ; > 0 = le démarrage guidé aide ; IC 95 % sur 5 graines")
    ax.set_title("Démarrage guidé par l'heuristique")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "warmstart_effect.png"), dpi=150)
    plt.close(fig)

# ---- 3. alertes en retard : retour selon le retard k
p = os.path.join(T, "delay_effect.csv")
if os.path.exists(p):
    d = pd.read_csv(p)
    d["k"] = d["retard"].str.lstrip("k").astype(int)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (cfg, g) in enumerate(d.groupby("config")):
        g = g.sort_values("k")
        ax.errorbar(g["k"] + 0.04 * (i - 0.5), g["mean"], yerr=[g["mean"] - g["ci_low"], g["ci_high"] - g["mean"]],
                    marker="o", capsize=3, label=cfg)
    h = d.drop_duplicates("k").sort_values("k")
    ax.plot(h["k"], h["heuristique"], "r--", marker="s", label="restore_if_alert")
    ax.plot(h["k"], h["aleatoire"], "k:", marker="x", label="aléatoire")
    ax.set_xticks(sorted(d["k"].unique()))
    ax.set_xlabel("retard des alertes (pas)")
    ax.set_ylabel("retour moyen (bruit medium)")
    ax.set_title("Alertes en retard (agents entraînés avec le protocole de l'étude 1)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "delay_effect.png"), dpi=150)
    plt.close(fig)
print("Figures écrites dans", F)
