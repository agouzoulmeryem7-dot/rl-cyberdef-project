"""Analyse QUALITATIVE du comportement des 8 configurations DQN (D0U0P0 ... D1U1P1) et de la
référence RestoreIfAlert, sous bruit medium (par défaut).

Ce que fait le script (aucun ré-entraînement, aucun fichier existant modifié) :
  1. recharge results/campaign/<noise>/<config>/seed_<k>/model.pt (lecture seule) ;
  2. rejoue chaque modèle (politique gloutonne, epsilon = 0) et RestoreIfAlert sur de NOUVELLES graines
     d'évaluation (>= 300000, jamais utilisées : 100000+ = réglage, 200000+ = campagne) ;
  3. à chaque pas, décode l'action (0 = rien ; 1 + kind*N + host) et regarde l'état CACHÉ réel de l'hôte
     AVANT l'action (env.infected / env.isolated / env.patched) pour distinguer hôte infecté / sain ;
  4. enregistre les compteurs d'actions + les métriques d'épisode de l'environnement ;
  5. agrège (unité statistique = la graine d'entraînement, comme analyze_secondary.py).

Définition des compteurs (une action par pas) :
  n_noop, n_isolate, n_restore, n_patch : nombre d'actions de chaque type.
  isolate_infected   : isolation d'un hôte infecté et pas encore isolé     (utile : stoppe la propagation)
  isolate_healthy    : isolation d'un hôte sain et pas encore isolé        (== env healthy_isolations)
  isolate_redundant  : isolation d'un hôte DÉJÀ isolé                      (action sans effet)
  restore_infected   : restauration d'un hôte infecté                      (utile : nettoie)
  restore_healthy    : restauration d'un hôte sain                         (== env healthy_restorations)
  patch_infected     : patch d'un hôte infecté non patché                  (sans effet selon env.py)
  patch_healthy      : patch d'un hôte sain non patché                     (préventif)
  patch_redundant    : patch d'un hôte DÉJÀ patché                         (action sans effet)

Sorties dans results/secondary/qualitative/ :
  qualitative_episodes.csv     une ligne par (politique, graine d'entraînement, épisode d'évaluation)
  qualitative_runs.csv         une ligne par run (moyenne des épisodes) : unité statistique
  qualitative_summary.csv      format long : config, metric, mean, std, ci_low, ci_high, n_runs
  qualitative_summary_wide.csv moyennes seulement, une ligne par config
  qualitative_vs_baseline.csv  écart (run DQN - RestoreIfAlert) sur les MÊMES graines d'éval., IC95 % Student
  summary_qualitative.txt      résumé lisible (aucune conclusion écrite : à interpréter avec les IC)

Lancement (depuis la racine du projet) :
  python scripts/analyze_qualitative.py
"""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef import CyberDefenseEnv, EnvConfig, NOISE_LEVELS
from cyberdef.baselines import RestoreIfAlert
from cyberdef.dqn import DQNAgent
from cyberdef.env import ISOLATE, PATCH, RESTORE
from cyberdef.stats import t_ci

# Même ordre que campaign.ALL_CODES (itertools.product([False, True], repeat=3))
ALL_CODES = [f"D{d}U{u}P{p}" for d, u, p in itertools.product([0, 1], repeat=3)]
BASELINE_NAME = "restore_if_alert"
MIN_EVAL_SEED = 300_000

COUNT_COLS = ["n_noop", "n_isolate", "n_restore", "n_patch",
              "isolate_infected", "isolate_healthy", "isolate_redundant",
              "restore_infected", "restore_healthy",
              "patch_infected", "patch_healthy", "patch_redundant"]
# clés réellement produites par CyberDefenseEnv (info["episode_metrics"])
ENV_METRICS = ["return", "final_infected_frac", "peak_infected_frac", "availability",
               "healthy_unavailable_mean", "healthy_isolations", "healthy_restorations"]
EXTRA_COLS = ["noop_frac", "mean_infected", "mean_unavailable", "first_restore_infected_step"]
PERF_COLS = ENV_METRICS + EXTRA_COLS[1:]
DERIVED_COLS = ["restore_precision", "isolate_precision"]      # calculés au niveau du run
SUMMARY_METRICS = COUNT_COLS + ["noop_frac"] + ENV_METRICS + EXTRA_COLS[1:] + DERIVED_COLS
VS_BASE_METRICS = ["return", "availability", "healthy_unavailable_mean", "final_infected_frac",
                   "peak_infected_frac", "restore_healthy", "restore_infected", "n_noop"]


def parse_code(code):
    m = re.fullmatch(r"D([01])U([01])P([01])", code)
    if m is None:
        raise ValueError(f"code de configuration invalide : {code!r}")
    return {"use_double": m[1] == "1", "use_dueling": m[2] == "1", "use_per": m[3] == "1"}


def ci(values):
    """(moyenne, écart-type, ic_bas, ic_haut) ; IC de Student via cyberdef.stats.t_ci (n >= 2)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, np.nan
    if len(v) < 2:
        return float(v[0]), np.nan, np.nan, np.nan
    m, lo, hi = t_ci(v)
    return float(m), float(v.std(ddof=1)), float(lo), float(hi)


# --------------------------------------------------------------------------- un épisode
def run_episode(env, policy, eval_seed):
    """Rejoue un épisode et compte les actions selon l'état caché AVANT l'action."""
    n = env.cfg.n_hosts
    n_actions = env.action_space.n
    obs, _ = env.reset(seed=eval_seed)
    c = dict.fromkeys(COUNT_COLS, 0)
    first_restore = np.nan
    ret, step, inf_sum, unav_sum, done, info = 0.0, 0, 0, 0, False, {}
    while not done:
        action = int(policy(obs))
        if not 0 <= action < n_actions:
            raise ValueError(f"action hors de l'espace : {action} (n_actions={n_actions})")
        if action == 0:
            c["n_noop"] += 1
        else:
            kind, host = divmod(action - 1, n)
            infected = bool(env.infected[host])
            if kind == ISOLATE:
                c["n_isolate"] += 1
                if env.isolated[host]:
                    c["isolate_redundant"] += 1
                elif infected:
                    c["isolate_infected"] += 1
                else:
                    c["isolate_healthy"] += 1
            elif kind == RESTORE:
                c["n_restore"] += 1
                if infected:
                    c["restore_infected"] += 1
                    if np.isnan(first_restore):
                        first_restore = float(step + 1)
                else:
                    c["restore_healthy"] += 1
            elif kind == PATCH:
                c["n_patch"] += 1
                if env.patched[host]:
                    c["patch_redundant"] += 1
                elif infected:
                    c["patch_infected"] += 1
                else:
                    c["patch_healthy"] += 1
            else:
                raise ValueError(f"type d'action inconnu : {kind}")
        obs, reward, terminated, truncated, info = env.step(action)
        step += 1
        ret += reward
        inf_sum += info["n_infected"]
        unav_sum += info["n_unavailable"]
        done = terminated or truncated

    em = info["episode_metrics"]
    # --- contrôles de cohérence avec l'environnement ---
    if sum(c[k] for k in ("n_noop", "n_isolate", "n_restore", "n_patch")) != step:
        raise RuntimeError("la somme des actions comptées ne vaut pas le nombre de pas")
    if abs(ret - em["return"]) > 1e-6:
        raise RuntimeError(f"retour recalculé {ret} != retour de l'environnement {em['return']}")
    if c["restore_healthy"] != em["healthy_restorations"]:
        raise RuntimeError("restore_healthy != healthy_restorations de l'environnement")
    if c["isolate_healthy"] != em["healthy_isolations"]:
        raise RuntimeError("isolate_healthy != healthy_isolations de l'environnement")

    row = {"eval_seed": eval_seed, "n_steps": step, **c, "noop_frac": c["n_noop"] / step,
           "mean_infected": inf_sum / step, "mean_unavailable": unav_sum / step,
           "first_restore_infected_step": first_restore}
    row.update({k: em[k] for k in ENV_METRICS})
    return row


def evaluate_episodes(env, policy, seeds):
    return [run_episode(env, policy, s) for s in seeds]


# --------------------------------------------------------------------------- campagne (lecture seule)
def check_campaign_run(base, noise, code, seed, env_cfg):
    """Retourne (chemin du modèle, protocol_hash) ou None si le run est absent/incomplet."""
    d = os.path.join(base, noise, code, f"seed_{seed}")
    done, meta, model = (os.path.join(d, f) for f in ("done.json", "meta.json", "model.pt"))
    if not (os.path.exists(done) and os.path.exists(model)):
        return None
    with open(done, encoding="utf-8") as f:
        h = json.load(f).get("protocol_hash")
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("noise") != noise or m.get("config") != code or m.get("seed") != seed:
            raise RuntimeError(f"{meta} ne correspond pas à (noise, config, seed) = ({noise}, {code}, {seed})")
        if m.get("env") != dict(env_cfg.__dict__):
            raise RuntimeError(f"{meta} : la config d'environnement du run diffère de EnvConfig().with_noise"
                               f"({noise!r}) actuel. Évaluation non comparable : arrêt.")
    return model, h


# --------------------------------------------------------------------------- agrégation
def build_runs(df):
    g = df.groupby(["kind", "config", "seed"], sort=False)
    runs = g[COUNT_COLS + ["noop_frac"] + PERF_COLS].mean().reset_index()
    sums = g[["n_restore", "restore_infected", "n_isolate", "isolate_infected"]].sum().reset_index()
    runs["restore_precision"] = np.where(sums["n_restore"] > 0,
                                         sums["restore_infected"] / sums["n_restore"].replace(0, np.nan), np.nan)
    runs["isolate_precision"] = np.where(sums["n_isolate"] > 0,
                                         sums["isolate_infected"] / sums["n_isolate"].replace(0, np.nan), np.nan)
    return runs


def build_summary(runs, order):
    rows = []
    for name in order:
        sub = runs[runs["config"] == name]
        if sub.empty:
            continue
        for metric in SUMMARY_METRICS:
            m, sd, lo, hi = ci(sub[metric].values)
            rows.append({"config": name, "metric": metric, "mean": m, "std": sd, "ci_low": lo, "ci_high": hi,
                         "n_runs": int(sub[metric].notna().sum())})
    return pd.DataFrame(rows)


def build_vs_baseline(runs, codes):
    base = runs[runs["config"] == BASELINE_NAME]
    if base.empty:
        return pd.DataFrame()
    rows = []
    for code in codes:
        sub = runs[runs["config"] == code]
        if sub.empty:
            continue
        for metric in VS_BASE_METRICS:
            diff = sub[metric].values - float(base[metric].iloc[0])
            m, sd, lo, hi = ci(diff)
            rows.append({"config": code, "metric": metric, "baseline": float(base[metric].iloc[0]),
                         "dqn_mean": float(sub[metric].mean()), "diff_mean": m, "ci_low": lo, "ci_high": hi,
                         "n_runs": len(diff)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaign", default="results/campaign")
    ap.add_argument("--out", default="results/secondary/qualitative")
    ap.add_argument("--noise", choices=list(NOISE_LEVELS), default="medium")
    ap.add_argument("--eval-seed-base", type=int, default=MIN_EVAL_SEED)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="graines d'entraînement")
    ap.add_argument("--codes", nargs="+", default=ALL_CODES)
    ap.add_argument("--strict", action="store_true", help="erreur si un run de la campagne est manquant")
    a = ap.parse_args()

    if a.eval_seed_base < MIN_EVAL_SEED:
        sys.exit(f"--eval-seed-base doit être >= {MIN_EVAL_SEED} (100000+ : réglage ; 200000+ : campagne)")
    for code in a.codes:
        parse_code(code)
    if os.path.abspath(a.out).startswith(os.path.abspath(a.campaign) + os.sep):
        sys.exit("--out ne doit pas se trouver dans le dossier de la campagne (lecture seule)")

    import torch
    torch.set_num_threads(1)

    cfg = EnvConfig().with_noise(a.noise)
    env = CyberDefenseEnv(cfg)
    eval_seeds = [a.eval_seed_base + k for k in range(a.episodes)]
    print(f"bruit={a.noise} (fp={cfg.fp_rate}, fn={cfg.fn_rate}) | {a.episodes} épisodes | "
          f"graines d'éval {eval_seeds[0]}..{eval_seeds[-1]} | n_actions={env.action_space.n}", flush=True)

    # 1) inventaire des runs
    jobs, missing, hashes = [], [], set()
    for code in a.codes:
        for s in a.seeds:
            found = check_campaign_run(a.campaign, a.noise, code, s, cfg)
            if found is None:
                missing.append((code, s))
            else:
                jobs.append((code, s, found[0]))
                hashes.add(found[1])
    if len(hashes) > 1:
        sys.exit(f"runs produits avec plusieurs protocoles : {sorted(map(str, hashes))}")
    if missing:
        msg = f"{len(missing)} run(s) manquant(s) : " + ", ".join(f"{c}/seed_{s}" for c, s in missing)
        if a.strict:
            sys.exit(msg)
        print("ATTENTION " + msg, flush=True)
    if not jobs:
        sys.exit(f"aucun run trouvé dans {a.campaign}/{a.noise}")

    rows = []
    # 2) références : RestoreIfAlert (déterministe, sans entraînement), mêmes graines d'évaluation
    print("évaluation de restore_if_alert ...", flush=True)
    for r in evaluate_episodes(env, RestoreIfAlert(cfg.n_hosts), eval_seeds):
        rows.append({"kind": "heuristic", "config": BASELINE_NAME, "noise": a.noise, "seed": -1,
                     "use_double": "", "use_dueling": "", "use_per": "", **r})

    # 3) les modèles DQN
    for i, (code, s, model) in enumerate(jobs, 1):
        agent = DQNAgent.from_checkpoint(model, seed=0, device="cpu")
        flags = parse_code(code)
        got = {k: getattr(agent.cfg, k) for k in flags}
        if got != flags:
            raise RuntimeError(f"{model} : drapeaux du checkpoint {got} != drapeaux du code {code} {flags}")
        if (agent.obs_dim, agent.n_actions) != (env.observation_space.shape[0], env.action_space.n):
            raise RuntimeError(f"{model} : dimensions incompatibles avec l'environnement")
        eps = evaluate_episodes(env, agent.greedy_policy(), eval_seeds)
        for r in eps:
            rows.append({"kind": "dqn", "config": code, "noise": a.noise, "seed": s, **flags, **r})
        print(f"[{i:2d}/{len(jobs)}] {code} seed_{s} : retour moyen {np.mean([r['return'] for r in eps]):8.1f}",
              flush=True)

    # 4) écriture
    os.makedirs(a.out, exist_ok=True)
    cols = ["kind", "config", "noise", "seed", "eval_seed", "use_double", "use_dueling", "use_per", "n_steps",
            *COUNT_COLS, "noop_frac", *PERF_COLS]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(os.path.join(a.out, "qualitative_episodes.csv"), index=False)

    runs = build_runs(df)
    runs.to_csv(os.path.join(a.out, "qualitative_runs.csv"), index=False)
    order = [c for c in a.codes if c in set(runs["config"])] + [BASELINE_NAME]
    summary = build_summary(runs, order)
    summary.to_csv(os.path.join(a.out, "qualitative_summary.csv"), index=False)
    wide = summary.pivot(index="config", columns="metric", values="mean").reindex(order)[SUMMARY_METRICS]
    wide.to_csv(os.path.join(a.out, "qualitative_summary_wide.csv"))
    vs = build_vs_baseline(runs, a.codes)
    vs.to_csv(os.path.join(a.out, "qualitative_vs_baseline.csv"), index=False)

    # 5) résumé lisible
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 50)
    key = ["n_noop", "n_isolate", "n_restore", "n_patch", "restore_infected", "restore_healthy",
           "isolate_healthy", "patch_healthy", "return", "availability", "healthy_unavailable_mean"]
    out = [f"=== Analyse qualitative | bruit {a.noise} | {a.episodes} épisodes/politique | graines d'éval "
           f"{eval_seeds[0]}..{eval_seeds[-1]} | {len(jobs)} runs DQN + {BASELINE_NAME} ===",
           "(moyennes par épisode ; DQN : moyenne sur les graines d'entraînement)", "",
           wide[key].round(2).to_string(), ""]
    if missing:
        out.append("Runs manquants : " + ", ".join(f"{c}/seed_{s}" for c, s in missing) + "\n")
    if not vs.empty:
        out.append("=== Écart DQN - RestoreIfAlert, mêmes graines d'évaluation (moyenne [IC95 % Student sur les "
                   "graines d'entraînement]) ; >0 = DQN meilleur pour return/availability, "
                   "<0 = DQN meilleur pour les autres métriques de coût ===")
        for metric in ("return", "availability", "healthy_unavailable_mean", "restore_healthy"):
            out.append(f"-- {metric}")
            for _, r in vs[vs["metric"] == metric].iterrows():
                out.append(f"   {r['config']}: {r['diff_mean']:9.3f} [{r['ci_low']:9.3f}, {r['ci_high']:9.3f}] "
                           f"(n={int(r['n_runs'])})")
    text = "\n".join(out)
    print("\n" + text)
    with open(os.path.join(a.out, "summary_qualitative.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"\nÉcrit dans {a.out} : qualitative_episodes.csv ({len(df)} lignes), qualitative_runs.csv "
          f"({len(runs)}), qualitative_summary.csv ({len(summary)}), qualitative_summary_wide.csv, "
          f"qualitative_vs_baseline.csv, summary_qualitative.txt")


if __name__ == "__main__":
    main()