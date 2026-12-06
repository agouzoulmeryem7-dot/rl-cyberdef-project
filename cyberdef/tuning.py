"""ÉTUDE 2, phase A : réglage du DQN de base sur des graines de VALIDATION (jamais sur les graines d'évaluation).

Les 12 jeux d'hyperparamètres, les graines et le critère de choix sont fixés ici AVANT le lancement
(voir docs/plan_etude2.md). Graines d'entraînement 100-102, évaluation de validation 400000+ (≠ 200000+ de l'étude 1).
Sorties : results/tuning/<bruit>/<nom>/seed_<k>/{training.csv, eval.csv, done.json}."""
from __future__ import annotations

import csv
import dataclasses
import json
import os
import shutil
import time

import numpy as np

from .campaign import load_protocol, make_cfg, protocol_hash
from .env import CyberDefenseEnv, EnvConfig

TUNING_SEEDS = (100, 101, 102)
VALIDATION_SEED_BASE = 400_000
TUNING_NOISES = ("medium", "high")

# nom -> écarts par rapport au protocole de l'étude 1 (« ref » = aucun écart = témoin)
GRID = {
    "ref": {},
    "lr1e-3": {"lr": 1e-3},
    "lr1e-4": {"lr": 1e-4},
    "g0.95": {"gamma": 0.95},
    "g0.99": {"gamma": 0.99},
    "eps80k": {"eps_decay_steps": 80_000},
    "tu50": {"target_update_every": 50},
    "tu1000": {"target_update_every": 1000},
    "b128": {"batch_size": 128},
    "lr1e-3_g0.95": {"lr": 1e-3, "gamma": 0.95},
    "h256": {"hidden_sizes": (256, 256)},
    "ep6000": {"n_episodes": 6000},
}


# Phase A2 (amendement du 3 décembre 2026, décidé après les résultats de la phase A : lr 1e-4 était la plus petite
# valeur testée). Témoin de la phase A2 = « lr1e-4 » (déjà mesuré en phase A, mêmes graines : non relancé).
GRID2 = {
    "lr5e-5": {"lr": 5e-5},
    "lr3e-5": {"lr": 3e-5},
    "lr1e-4_eps80k": {"lr": 1e-4, "eps_decay_steps": 80_000},
    "lr1e-4_ep6000": {"lr": 1e-4, "n_episodes": 6000},
}
STAGE2_CONTROL = "lr1e-4"
ALL_SETS = {**GRID, **GRID2}


def make_tuning_cfg(proto: dict, name: str):
    cfg = make_cfg(proto, "D0U0P0")                     # DQN de base : aucune amélioration
    return dataclasses.replace(cfg, **ALL_SETS[name])


def tuning_jobs(noises=TUNING_NOISES, names=None, seeds=TUNING_SEEDS):
    names = names or list(GRID)
    return [(n, name, s) for s in seeds for n in noises for name in names]


def shard(jobs, k: int, n: int):
    return [j for i, j in enumerate(jobs) if i % n == k]


def job_dir(root, noise, name, seed):
    return os.path.join(root, noise, name, f"seed_{seed}")


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_tuning_job(noise: str, name: str, seed: int, proto_path: str, root: str) -> dict:
    import torch
    from .dqn import train_dqn
    from .evaluate import evaluate_policy

    proto = load_protocol(proto_path)
    h = protocol_hash(proto)
    final = job_dir(root, noise, name, seed)
    done_f = os.path.join(final, "done.json")
    if os.path.exists(done_f) and json.load(open(done_f)).get("protocol_hash") == h:
        return {"noise": noise, "name": name, "seed": seed, "status": "skipped"}
    torch.set_num_threads(1)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cfg = make_tuning_cfg(proto, name)
    env_cfg = EnvConfig().with_noise(noise)
    t0 = time.time()
    agent, rows = train_dqn(CyberDefenseEnv(env_cfg), cfg, seed=seed, env_seed_stride=proto["env_seed_stride"])
    train_s = time.time() - t0
    _write_csv(os.path.join(tmp, "training.csv"), [{"name": name, "noise": noise, **r} for r in rows])
    ev = evaluate_policy(agent.greedy_policy(), env_cfg, proto["evaluation"]["n_episodes"], seed_base=VALIDATION_SEED_BASE)
    _write_csv(os.path.join(tmp, "eval.csv"), [{"name": name, "noise": noise, "seed": seed, "eval_seed": r["env_seed"], **r} for r in ev])
    json.dump({"protocol_hash": h, "name": name, "noise": noise, "seed": seed, "overrides": {k: list(v) if isinstance(v, tuple) else v for k, v in ALL_SETS[name].items()},
               "train_seconds": round(train_s, 1), "val_return_mean": float(np.mean([r["return"] for r in ev]))},
              open(os.path.join(tmp, "done.json"), "w"))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return {"noise": noise, "name": name, "seed": seed, "status": "done", "train_seconds": train_s,
            "val_return_mean": float(np.mean([r["return"] for r in ev]))}
