
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# 1. Chemins
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TABLES_DIR = BASE_DIR / "results" / "secondary" / "tables"
OUTPUT_DIR = BASE_DIR / "results" / "secondary" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Chargement des résultats
# --------------------------------------------------

shift = pd.read_csv(TABLES_DIR / "shift_matrix.csv")
warmstart = pd.read_csv(TABLES_DIR / "warmstart_effect.csv")
delay = pd.read_csv(TABLES_DIR / "delay_effect.csv")

print("Fichiers CSV chargés avec succès.")


# --------------------------------------------------
# 3. Figure 1 : Heatmap du décalage de bruit
# --------------------------------------------------

configs = ["D0U0P0", "D1U1P1"]
noise_levels = ["low", "medium", "high"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, config in zip(axes, configs):

    data = shift[shift["portee"] == config]

    matrix = data.pivot(
        index="train_noise",
        columns="eval_noise",
        values="mean"
    )

    matrix = matrix.reindex(
        index=noise_levels,
        columns=noise_levels
    )

    image = ax.imshow(matrix.values, aspect="auto")

    ax.set_title(f"Configuration {config}")
    ax.set_xlabel("Bruit d'évaluation")
    ax.set_ylabel("Bruit d'entraînement")

    ax.set_xticks(range(len(noise_levels)))
    ax.set_xticklabels(noise_levels)

    ax.set_yticks(range(len(noise_levels)))
    ax.set_yticklabels(noise_levels)

    for i in range(len(noise_levels)):
        for j in range(len(noise_levels)):
            value = matrix.iloc[i, j]
            ax.text(
                j, i, f"{value:.1f}",
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax, label="Retour moyen")

fig.suptitle("Expérience 1 : Décalage de bruit")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure1_heatmap_shift.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 4. Figure 2 : Démarrage guidé (chaud vs froid)
# --------------------------------------------------

warmstart["label"] = (
    warmstart["noise"] + "\n" + warmstart["config"]
)

x = np.arange(len(warmstart))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width / 2,
    warmstart["chaud"],
    width,
    label="Démarrage guidé (chaud)"
)

ax.bar(
    x + width / 2,
    warmstart["froid"],
    width,
    label="Démarrage classique (froid)"
)

ax.set_title("Expérience 2 : Démarrage guidé vs classique")
ax.set_xlabel("Niveau de bruit et configuration")
ax.set_ylabel("Retour moyen")

ax.set_xticks(x)
ax.set_xticklabels(warmstart["label"])

ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure2_warmstart.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 5. Figure 3 : Effet du retard des alertes
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

delay_order = ["k0", "k1", "k3"]

for ax, config in zip(axes, configs):

    data = delay[delay["config"] == config].copy()

    data["retard"] = pd.Categorical(
        data["retard"],
        categories=delay_order,
        ordered=True
    )

    data = data.sort_values("retard")

    x_values = np.arange(len(data))

    means = data["mean"].to_numpy()
    lower = data["ci_low"].to_numpy()
    upper = data["ci_high"].to_numpy()

    errors = np.vstack([
        means - lower,
        upper - means
    ])

    ax.errorbar(
        x_values,
        means,
        yerr=errors,
        marker="o",
        capsize=5,
        label=config
    )

    heuristic = data["heuristique"].to_numpy()

    ax.plot(
        x_values,
        heuristic,
        marker="s",
        linestyle="--",
        label="Heuristique"
    )

    ax.set_title(f"Configuration {config}")
    ax.set_xlabel("Retard des alertes")
    ax.set_ylabel("Retour moyen")

    ax.set_xticks(x_values)
    ax.set_xticklabels(data["retard"].astype(str))

    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("Expérience 4 : Effet du retard des alertes")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure3_delay.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 6. Fin
# --------------------------------------------------

print("\nLes trois figures ont été générées avec succès :")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"- {file}")

print("\nDossier de sortie :", OUTPUT_DIR)
