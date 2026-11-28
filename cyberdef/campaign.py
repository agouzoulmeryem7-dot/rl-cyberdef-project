"""Campagne d'ablation 2^3 : logique réutilisable (la CLI est dans scripts/run_campaign.py).

Un « run » = (niveau de bruit, configuration, graine). Chaque run écrit SON dossier :

  results/campaign/<noise>/<config>/seed_<k>/
      training.csv   une ligne par épisode d'entraînement (config, noise, seed, episode, reward, ...)
      eval.csv       une ligne par épisode d'évaluation (ε = 0, graines d'environnement >= 200000)
      model.pt       poids du Q-network final
      meta.json      protocole, hyperparamètres, durée, hash du protocole
      done.json      écrit en DERNIER : sa présence = run terminé

Le dossier est d'abord construit sous un nom temporaire puis renommé : une coupure (Kaggle, Ctrl-C)
ne laisse jamais de run à moitié écrit, et un run terminé n'est jamais refait (reprise automatique).

Codes de configuration D<d>U<u>P<p> (1 = amélioration activée ; volontairement non numériques pour que
pandas ne les lise pas comme des entiers et ne perde pas les zéros) : 'D0U0P0' DQN de base, 'D1U0P0' Double seul,
'D0U1P0' Dueling seul, 'D0U0P1' PER seul, 'D1U1P1' les trois.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import time

import numpy as np

from .dqn import DQNConfig, train_dqn
from .env import NOISE_LEVELS, CyberDefenseEnv, EnvConfig
from .evaluate import evaluate_policy

def flags_to_code(use_double: bool, use_dueling: bool, use_per: bool) -> str:
    return f"D{int(use_double)}U{int(use_dueling)}P{int(use_per)}"


ALL_CODES = [flags_to_code(*bits) for bits in itertools.product([False, True], repeat=3)]
EVAL_METRICS = ["return", "final_infected_frac", "peak_infected_frac", "availability",
                "healthy_unavailable_mean", "healthy_isolations", "healthy_restorations"]
TRAIN_COLS = ["config", "noise", "seed", "episode", "env_seed", "reward", "moving_avg_reward",
              "epsilon", "length", "total_steps", "mean_loss"]
EVAL_COLS = ["kind", "config", "noise", "seed", "eval_seed", "use_double", "use_dueling", "use_per",
             *EVAL_METRICS]


# --------------------------------------------------------------------------- protocole
def load_protocol(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        proto = json.load(f)
    for level in proto["noise_levels"]:
        if level not in NOISE_LEVELS:
            raise ValueError(f"niveau de bruit inconnu : {level}")
    max_train_seed = max(proto["seeds"]) * proto["env_seed_stride"] + proto["dqn"]["n_episodes"]
    if max_train_seed >= proto["evaluation"]["eval_seed_base"]:
        raise ValueError("les graines d'entraînement chevauchent les graines d'évaluation")
    return proto


def protocol_hash(proto: dict) -> str:
    """Empreinte du protocole (hors commentaires) + niveaux de bruit réellement codés dans env.py."""
    core = {k: v for k, v in proto.items() if not k.startswith("_")}
    core["noise_values"] = {k: list(NOISE_LEVELS[k]) for k in proto["noise_levels"]}
    blob = json.dumps(core, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def code_to_flags(code: str) -> dict:
    m = re.fullmatch(r"D([01])U([01])P([01])", code)
    if m is None:
        raise ValueError(f"code de configuration invalide : {code!r} (attendu : D0U0P0 ... D1U1P1)")
    return {"use_double": m[1] == "1", "use_dueling": m[2] == "1", "use_per": m[3] == "1"}


def make_cfg(proto: dict, code: str) -> DQNConfig:
    """Mêmes hyperparamètres pour les 8 configurations : seuls les trois drapeaux changent."""
    d = dict(proto["dqn"])
    d["hidden_sizes"] = tuple(d["hidden_sizes"])
    return DQNConfig(**d, **code_to_flags(code))


def build_jobs(proto: dict, noises=None, codes=None, seeds=None) -> list[tuple[str, str, int]]:
    """Ordre seed -> bruit -> config : si la campagne est interrompue, toutes les configurations
    ont déjà le même nombre de graines (ablation équilibrée)."""
    noises = noises or proto["noise_levels"]
    codes = codes or ALL_CODES
    seeds = proto["seeds"] if seeds is None else seeds
    return [(n, c, s) for s in seeds for n in noises for c in codes]


# --------------------------------------------------------------------------- un run
def run_dir(out_root: str, noise: str, code: str, seed: int) -> str:
    return os.path.join(out_root, noise, code, f"seed_{seed}")


def is_done(out_root: str, noise: str, code: str, seed: int, proto_hash: str | None = None) -> bool:
    path = os.path.join(run_dir(out_root, noise, code, seed), "done.json")
    if not os.path.exists(path):
        return False
    if proto_hash is not None:
        with open(path, encoding="utf-8") as f:
            found = json.load(f).get("protocol_hash")
        if found != proto_hash:
            raise RuntimeError(
                f"{path} a été produit avec un autre protocole ({found} != {proto_hash}). "
                "Ne mélangez pas des protocoles : utilisez un autre dossier de sortie.")
    return True


def _write_csv(path: str, cols: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def run_one(noise: str, code: str, seed: int, proto: dict, out_root: str, log_every: int = 0) -> dict:
    """Entraîne, évalue (ε = 0) et enregistre un run. Ne refait pas un run déjà terminé."""
    import torch

    h = protocol_hash(proto)
    final = run_dir(out_root, noise, code, seed)
    if is_done(out_root, noise, code, seed, h):
        return {"noise": noise, "config": code, "seed": seed, "status": "skipped"}
    torch.set_num_threads(1)
    tmp = final + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    cfg = make_cfg(proto, code)
    env_cfg = EnvConfig().with_noise(noise)
    flags = code_to_flags(code)
    stride = proto["env_seed_stride"]

    t0 = time.time()
    agent, rows = train_dqn(CyberDefenseEnv(env_cfg), cfg, seed=seed, log_every=log_every,
                            env_seed_stride=stride)
    train_s = time.time() - t0
    _write_csv(os.path.join(tmp, "training.csv"), TRAIN_COLS,
               [{"config": code, "noise": noise, **r} for r in rows])
    agent.save(os.path.join(tmp, "model.pt"))

    ev = proto["evaluation"]
    ev_rows = evaluate_policy(agent.greedy_policy(), env_cfg, ev["n_episodes"], seed_base=ev["eval_seed_base"])
    _write_csv(os.path.join(tmp, "eval.csv"), EVAL_COLS,
               [{"kind": "agent", "config": code, "noise": noise, "seed": seed, "eval_seed": r["env_seed"],
                 **flags, **r} for r in ev_rows])

    mean_ret = float(np.mean([r["return"] for r in ev_rows]))
    meta = {"noise": noise, "config": code, "seed": seed, "flags": flags, "dqn": cfg.to_dict(),
            "env": dict(env_cfg.__dict__), "evaluation": ev, "env_seed_stride": stride,
            "protocol_hash": h, "train_seconds": round(train_s, 1), "torch": torch.__version__}
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(tmp, "done.json"), "w", encoding="utf-8") as f:
        json.dump({"protocol_hash": h, "eval_return_mean": mean_ret, "train_seconds": round(train_s, 1)}, f)
    if os.path.exists(final):          # run incomplet laissé par une ancienne version : on le remplace
        shutil.rmtree(final)
    os.replace(tmp, final)
    return {"noise": noise, "config": code, "seed": seed, "status": "done",
            "eval_return_mean": mean_ret, "train_seconds": train_s}


# --------------------------------------------------------------------------- regroupement
def collect(out_root: str, out_train: str, out_eval: str) -> dict:
    """Fusionne tous les runs terminés en deux fichiers plats (courbes brutes + évaluations)."""
    n_runs, n_train, n_eval = 0, 0, 0
    with open(out_train, "w", newline="", encoding="utf-8") as ft, \
            open(out_eval, "w", newline="", encoding="utf-8") as fe:
        wt = csv.DictWriter(ft, fieldnames=TRAIN_COLS)
        we = csv.DictWriter(fe, fieldnames=EVAL_COLS)
        wt.writeheader()
        we.writeheader()
        for noise in sorted(os.listdir(out_root)) if os.path.isdir(out_root) else []:
            if noise not in NOISE_LEVELS:
                continue
            for code in ALL_CODES:
                base = os.path.join(out_root, noise, code)
                if not os.path.isdir(base):
                    continue
                for sd in sorted(os.listdir(base)):
                    d = os.path.join(base, sd)
                    if not (sd.startswith("seed_") and os.path.exists(os.path.join(d, "done.json"))):
                        continue
                    n_runs += 1
                    with open(os.path.join(d, "training.csv"), encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            wt.writerow(r)
                            n_train += 1
                    with open(os.path.join(d, "eval.csv"), encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            we.writerow(r)
                            n_eval += 1
        base_csv = os.path.join(out_root, "baselines", "eval.csv")   # références (aléatoire, heuristique)
        if os.path.exists(base_csv):
            with open(base_csv, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    we.writerow(r)
                    n_eval += 1
    return {"runs": n_runs, "training_rows": n_train, "eval_rows": n_eval}
