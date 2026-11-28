"""Analyse des résultats de la campagne : tableaux (CSV + LaTeX) et figures (PNG).

Entrées (produites par `run_campaign.py --collect`) :
  campaign_training_curves.csv : config, noise, seed, episode, reward, moving_avg_reward, ...
  campaign_eval.csv            : kind, config, noise, seed, eval_seed, return, availability, ...
Unité statistique = la graine d'entraînement. Les références (aléatoire, restaurer si alerte) n'ont pas de
graine d'entraînement : leur IC est un bootstrap sur les 100 épisodes d'évaluation.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .stats import bootstrap_ci, curve_band, factorial_effects, t_ci

NAMES = {"D0U0P0": "DQN de base", "D1U0P0": "Double", "D0U1P0": "Dueling", "D0U0P1": "PER",
         "D1U1P0": "Double+Dueling", "D1U0P1": "Double+PER", "D0U1P1": "Dueling+PER", "D1U1P1": "Double+Dueling+PER"}
ORDER = list(NAMES)
NOISES = ["low", "medium", "high"]
METRICS = ["return", "availability", "final_infected_frac"]
HEURISTIC = "restore_if_alert"


def load(train_csv: str, eval_csv: str):
    tr = pd.read_csv(train_csv, dtype={"config": str})
    ev = pd.read_csv(eval_csv, dtype={"config": str})
    return tr, ev


def noises_present(df) -> list[str]:
    return [n for n in NOISES if n in set(df["noise"])]


def per_seed(ev: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (bruit, config, graine) : moyenne des 100 épisodes d'évaluation."""
    a = ev[ev["kind"] == "agent"]
    cols = ["return", "availability", "final_infected_frac", "peak_infected_frac", "healthy_isolations",
            "healthy_unavailable_mean"]
    return a.groupby(["noise", "config", "seed"], as_index=False)[cols].mean()


def baselines_table(ev: pd.DataFrame) -> pd.DataFrame:
    b = ev[ev["kind"] == "baseline"]
    rows = []
    for (noise, cfg), g in b.groupby(["noise", "config"]):
        m, lo, hi = bootstrap_ci(g["return"].values, seed=0)
        rows.append({"noise": noise, "config": cfg, "return_mean": m, "ci_low": lo, "ci_high": hi,
                     "availability": g["availability"].mean(), "final_infected_frac": g["final_infected_frac"].mean(),
                     "n_episodes": len(g)})
    return pd.DataFrame(rows)


def final_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (noise, cfg), g in ps.groupby(["noise", "config"]):
        m, blo, bhi = bootstrap_ci(g["return"].values)
        _, tlo, thi = t_ci(g["return"].values)
        rows.append({"noise": noise, "config": cfg, "name": NAMES.get(cfg, cfg), "n_seeds": len(g),
                     "return_mean": m, "return_sd": g["return"].std(ddof=1), "boot_low": blo, "boot_high": bhi,
                     "t_low": tlo, "t_high": thi, "availability": g["availability"].mean(),
                     "final_infected_frac": g["final_infected_frac"].mean(),
                     "healthy_isolations": g["healthy_isolations"].mean()})
    df = pd.DataFrame(rows)
    df["_o"] = df["config"].map({c: i for i, c in enumerate(ORDER)})
    df["_n"] = df["noise"].map({n: i for i, n in enumerate(NOISES)})
    return df.sort_values(["_n", "_o"]).drop(columns=["_o", "_n"]).reset_index(drop=True)


def vs_heuristic(ev: pd.DataFrame) -> pd.DataFrame:
    """Différence appariée (même graines d'évaluation) agent − « restaurer si alerte », puis IC sur les graines."""
    h = ev[(ev["kind"] == "baseline") & (ev["config"] == HEURISTIC)][["noise", "eval_seed", "return"]]
    h = h.rename(columns={"return": "return_h"})
    a = ev[ev["kind"] == "agent"].merge(h, on=["noise", "eval_seed"], how="inner")
    a["diff"] = a["return"] - a["return_h"]
    s = a.groupby(["noise", "config", "seed"], as_index=False)["diff"].mean()
    rows = []
    for (noise, cfg), g in s.groupby(["noise", "config"]):
        m, lo, hi = t_ci(g["diff"].values)
        rows.append({"noise": noise, "config": cfg, "name": NAMES.get(cfg, cfg), "diff_mean": m, "t_low": lo,
                     "t_high": hi, "verdict": "meilleur" if lo > 0 else ("pire" if hi < 0 else "indistinguable")})
    df = pd.DataFrame(rows)
    df["_o"] = df["config"].map({c: i for i, c in enumerate(ORDER)})
    df["_n"] = df["noise"].map({n: i for i, n in enumerate(NOISES)})
    return df.sort_values(["_n", "_o"]).drop(columns=["_o", "_n"]).reset_index(drop=True)


def effects_table(ps: pd.DataFrame, metric: str = "return") -> pd.DataFrame:
    """Effets principaux et interactions du plan 2^3, une valeur par graine puis IC sur les graines."""
    rows = []
    for noise, g in ps.groupby("noise"):
        piv = g.pivot(index="seed", columns="config", values=metric)
        if not set(ORDER) <= set(piv.columns):
            continue
        per_seed_eff = []
        for sd, r in piv.iterrows():
            y = {(int(c[1]), int(c[3]), int(c[5])): r[c] for c in ORDER}
            per_seed_eff.append(factorial_effects(y))
        eff = pd.DataFrame(per_seed_eff)
        for name in eff.columns:
            m, tlo, thi = t_ci(eff[name].values)
            _, blo, bhi = bootstrap_ci(eff[name].values)
            rows.append({"noise": noise, "metric": metric, "effect": name, "mean": m, "t_low": tlo, "t_high": thi,
                         "boot_low": blo, "boot_high": bhi, "n_seeds": len(eff),
                         "significant_t": bool(tlo > 0 or thi < 0)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- sorties
def to_tex(df: pd.DataFrame, path: str, caption: str, floatfmt: str = "{:.1f}") -> None:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else floatfmt.format(v)
        return str(v).replace("_", "\\_").replace("%", "\\%")
    cols = list(df.columns)
    lines = ["\\begin{table}[ht]", "\\centering", "\\small",
             "\\begin{tabular}{" + "l" * len(cols) + "}", "\\hline",
             " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\", "\\hline"]
    lines += [" & ".join(cell(v) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\hline", "\\end{tabular}", "\\caption{" + caption + "}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_table(df: pd.DataFrame, out_dir: str, name: str, caption: str, floatfmt="{:.1f}") -> None:
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    to_tex(df, os.path.join(out_dir, f"{name}.tex"), caption, floatfmt)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_learning_curves(tr, base, out_dir, step: int = 10):
    plt = _plt()
    for noise in noises_present(tr):
        sub = tr[tr["noise"] == noise]
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True, sharey=True)
        curves = {}
        for cfg in ORDER:
            g = sub[sub["config"] == cfg]
            if g.empty:
                continue
            mat = g.pivot(index="seed", columns="episode", values="moving_avg_reward").values[:, ::step]
            ep = np.sort(g["episode"].unique())[::step]
            curves[cfg] = (ep, *curve_band(mat))
        for ax, cfg in zip(axes.ravel(), ORDER):
            if cfg not in curves:
                continue
            ep, m, lo, hi = curves[cfg]
            if cfg != "D0U0P0" and "D0U0P0" in curves:
                ep0, m0, _, _ = curves["D0U0P0"]
                ax.plot(ep0, m0, "k--", lw=1, label="DQN de base")
            ax.fill_between(ep, lo, hi, alpha=0.25)
            ax.plot(ep, m, lw=1.6, label=NAMES[cfg])
            for _, r in base[(base["noise"] == noise)].iterrows():
                ax.axhline(r["return_mean"], color="r" if r["config"] == HEURISTIC else "gray", ls=":", lw=1.2,
                           label=r["config"] if cfg == "D0U0P0" else None)
            ax.set_title(f"{cfg} : {NAMES[cfg]}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="lower right")
        for ax in axes[-1]:
            ax.set_xlabel("épisode d'entraînement")
        for ax in axes[:, 0]:
            ax.set_ylabel("récompense (moy. glissante 50)")
        fig.suptitle(f"Courbes d'apprentissage, bruit {noise} : moyenne sur les graines et bande bootstrap 95 %")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"learning_curves_{noise}.png"), dpi=140)
        plt.close(fig)


def fig_final_returns(ps, ft, base, out_dir):
    plt = _plt()
    ns = noises_present(ps)
    fig, axes = plt.subplots(1, len(ns), figsize=(5.6 * len(ns), 5), sharey=False, squeeze=False)
    for ax, noise in zip(axes[0], ns):
        f = ft[ft["noise"] == noise].set_index("config")
        for i, cfg in enumerate(ORDER):
            if cfg not in f.index:
                continue
            pts = ps[(ps["noise"] == noise) & (ps["config"] == cfg)]["return"].values
            ax.scatter(np.full(len(pts), i) + np.linspace(-0.12, 0.12, len(pts)), pts, s=14, alpha=0.6, color="gray")
            ax.errorbar(i, f.loc[cfg, "return_mean"],
                        yerr=[[f.loc[cfg, "return_mean"] - f.loc[cfg, "t_low"]],
                              [f.loc[cfg, "t_high"] - f.loc[cfg, "return_mean"]]],
                        fmt="o", color="C0", capsize=4)
        for _, r in base[(base["noise"] == noise) & (base["config"] == HEURISTIC)].iterrows():
            ax.axhline(r["return_mean"], ls=":", color="r", label=r["config"])   # random omis : écrase l'échelle
        ax.set_xticks(range(8))
        ax.set_xticklabels([c for c in ORDER], rotation=60, fontsize=8)
        ax.set_title(f"bruit {noise}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("retour d'évaluation (ε = 0)")
    fig.suptitle("Performance finale : points = graines, barres = IC 95 % (Student) sur les graines (aléatoire ≈ −256, non tracé)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "final_returns.png"), dpi=140)
    plt.close(fig)


def fig_effects(et, out_dir):
    plt = _plt()
    ns = noises_present(et)
    if not ns:
        return
    fig, axes = plt.subplots(1, len(ns), figsize=(5.2 * len(ns), 4.2), sharex=True, squeeze=False)
    for ax, noise in zip(axes[0], ns):
        g = et[et["noise"] == noise].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        ax.errorbar(g["mean"], y, xerr=[g["mean"] - g["t_low"], g["t_high"] - g["mean"]], fmt="o", capsize=4)
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(g["effect"])
        ax.set_title(f"bruit {noise}")
        ax.set_xlabel("effet sur le retour (IC 95 %)")
        ax.grid(alpha=0.3)
    fig.suptitle("Effet de chaque composant (D = Double, U = Dueling, P = PER) et interactions")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "component_effects.png"), dpi=140)
    plt.close(fig)


def fig_tradeoff(ft, base, out_dir):
    plt = _plt()
    ns = noises_present(ft)
    fig, axes = plt.subplots(1, len(ns), figsize=(5.2 * len(ns), 4.6), squeeze=False)
    for ax, noise in zip(axes[0], ns):
        f = ft[ft["noise"] == noise]
        ax.scatter(f["availability"], f["final_infected_frac"], s=45)
        for _, r in f.iterrows():
            ax.annotate(r["config"], (r["availability"], r["final_infected_frac"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
        for _, r in base[base["noise"] == noise].iterrows():
            ax.scatter(r["availability"], r["final_infected_frac"], marker="s", s=60,
                       color="r" if r["config"] == HEURISTIC else "k", label=r["config"])
        ax.set_xlabel("disponibilité moyenne")
        ax.set_title(f"bruit {noise}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("fraction d'hôtes infectés en fin d'épisode")
    fig.suptitle("Compromis sécurité / disponibilité (meilleur = en bas à droite)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "security_availability.png"), dpi=140)
    plt.close(fig)


def fig_noise_effect(ft, base, out_dir):
    plt = _plt()
    ns = noises_present(ft)
    if len(ns) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for cfg in ORDER:
        f = ft[ft["config"] == cfg].set_index("noise").reindex(ns)
        ax.plot(ns, f["return_mean"], marker="o", lw=1.4, label=f"{cfg} {NAMES[cfg]}")
    for cfg, st in [(HEURISTIC, "r--"), ("random", "k--")]:
        b = base[base["config"] == cfg].set_index("noise").reindex(ns)
        ax.plot(ns, b["return_mean"], st, lw=2, label=cfg)
    ax.set_xlabel("niveau de bruit sur les alertes (FP et FN)")
    ax.set_ylabel("retour d'évaluation moyen")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_effect.png"), dpi=140)
    plt.close(fig)


def run(train_csv: str, eval_csv: str, out_root: str) -> str:
    tables, figures = os.path.join(out_root, "tables"), os.path.join(out_root, "figures")
    os.makedirs(tables, exist_ok=True)
    os.makedirs(figures, exist_ok=True)
    tr, ev = load(train_csv, eval_csv)
    ps, base = per_seed(ev), baselines_table(ev)

    ft = final_table(ps)
    save_table(ft.drop(columns=["name"]), tables, "final_performance",
               "Retour d'évaluation (moyenne sur les graines, IC 95 \\% de Student et bootstrap).")
    save_table(base, tables, "baselines", "Références (IC bootstrap sur les épisodes d'évaluation).")
    vh = vs_heuristic(ev)
    save_table(vh, tables, "vs_heuristic",
               "Différence appariée avec « restaurer si alerte » (IC 95 \\% sur les graines).")
    et = pd.concat([effects_table(ps, m) for m in METRICS], ignore_index=True)
    save_table(et, tables, "component_effects", "Effets des composants (plan factoriel $2^3$).", "{:.2f}")

    fig_learning_curves(tr, base, figures)
    fig_final_returns(ps, ft, base, figures)
    fig_effects(et[et["metric"] == "return"], figures)
    fig_tradeoff(ft, base, figures)
    fig_noise_effect(ft, base, figures)

    lines = ["RÉSUMÉ AUTOMATIQUE (à relire et interpréter ; unité = graine, IC 95 % de Student)", ""]
    for noise in noises_present(ft):
        lines.append(f"[bruit {noise}]")
        f = ft[ft["noise"] == noise]
        best = f.loc[f["return_mean"].idxmax()]
        lines.append(f"  meilleure configuration : {best['config']} ({best['name']}) retour {best['return_mean']:.1f}")
        h = base[(base["noise"] == noise) & (base["config"] == HEURISTIC)]
        if len(h):
            lines.append(f"  « restaurer si alerte » : {h['return_mean'].iloc[0]:.1f}")
        v = vh[vh["noise"] == noise]
        for k in ("meilleur", "pire", "indistinguable"):
            lines.append(f"  vs heuristique, {k} : {', '.join(v[v['verdict'] == k]['config']) or '-'}")
        e = et[(et["noise"] == noise) & (et["metric"] == "return") & et["significant_t"]]
        lines.append("  effets significatifs sur le retour : " +
                     (", ".join(f"{r.effect} ({r.mean:+.1f})" for r in e.itertuples()) or "aucun"))
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(tables, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text
