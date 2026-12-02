"""Expériences secondaires (exploratoires). Protocole principal inchangé : mêmes hyperparamètres,
mêmes graines d'entraînement (0-4), mêmes graines d'évaluation (200000+) que la campagne.
Sorties : results/secondary/<exp>/<noise>_<config>_<tag>/seed_<k>/{training.csv,eval.csv,done.json}."""
from __future__ import annotations

import csv
import json
import os
import shutil
import time

import numpy as np

from .baselines import RestoreIfAlert
from .campaign import load_protocol, make_cfg, protocol_hash
from .env import CyberDefenseEnv, EnvConfig
from .extensions import DelayedAlerts, collect_demos, evaluate_env, train_dqn_warm

N_DEMO_EPISODES = 200        # 200 x 50 pas = 10 000 transitions de démonstration (fixé AVANT lancement)
EPS_DEMO = 0.2


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def job_dir(root, exp, noise, code, tag, seed):
    return os.path.join(root, exp, f"{noise}_{code}_{tag}", f"seed_{seed}")


def run_secondary_job(spec: dict, proto_path: str, root: str) -> dict:
    """spec = {exp: 'warmstart'|'delay', noise, code, seed, delay (int), tag}. Reprise : un run terminé est sauté."""
    import torch
    from .dqn import train_dqn

    proto = load_protocol(proto_path)
    h = protocol_hash(proto)
    final = job_dir(root, spec["exp"], spec["noise"], spec["code"], spec["tag"], spec["seed"])
    done_f = os.path.join(final, "done.json")
    if os.path.exists(done_f) and json.load(open(done_f)).get("protocol_hash") == h:
        return {**spec, "status": "skipped"}
    torch.set_num_threads(1)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)

    cfg = make_cfg(proto, spec["code"])
    env_cfg = EnvConfig().with_noise(spec["noise"])
    stride, ev = proto["env_seed_stride"], proto["evaluation"]

    def make_env():
        e = CyberDefenseEnv(env_cfg)
        return DelayedAlerts(e, spec["delay"]) if spec.get("delay", 0) > 0 else e

    t0 = time.time()
    if spec["exp"] == "warmstart":
        demos = collect_demos(env_cfg, N_DEMO_EPISODES, spec["seed"], EPS_DEMO)
        agent, rows = train_dqn_warm(make_env(), cfg, seed=spec["seed"], demos=demos, env_seed_stride=stride)
    else:
        agent, rows = train_dqn(make_env(), cfg, seed=spec["seed"], env_seed_stride=stride)
    train_s = time.time() - t0
    write_csv(os.path.join(tmp, "training.csv"),
              [{"exp": spec["exp"], "config": spec["code"], "noise": spec["noise"], "tag": spec["tag"], **r} for r in rows])
    agent.save(os.path.join(tmp, "model.pt"))
    ev_rows = evaluate_env(make_env(), agent.greedy_policy(), ev["n_episodes"], ev["eval_seed_base"])
    write_csv(os.path.join(tmp, "eval.csv"),
              [{"exp": spec["exp"], "kind": "agent", "config": spec["code"], "noise": spec["noise"],
                "tag": spec["tag"], "seed": spec["seed"], "eval_seed": r["env_seed"], **r} for r in ev_rows])
    json.dump({"protocol_hash": h, "spec": spec, "train_seconds": round(train_s, 1),
               "eval_return_mean": float(np.mean([r["return"] for r in ev_rows]))}, open(os.path.join(tmp, "done.json"), "w"))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return {**spec, "status": "done", "train_seconds": train_s}


def jobs_for(exp: str, seeds=range(5)):
    codes = ["D0U0P0", "D1U1P1"]                 # base et combinaison complète (fixé AVANT lancement)
    out = []
    if exp == "warmstart":
        for noise in ("medium", "high"):
            for code in codes:
                for s in seeds:
                    out.append({"exp": exp, "noise": noise, "code": code, "seed": s, "delay": 0, "tag": "warm"})
    elif exp == "delay":
        for k in (1, 3):
            for code in codes:
                for s in seeds:
                    out.append({"exp": exp, "noise": "medium", "code": code, "seed": s, "delay": k, "tag": f"k{k}"})
    else:
        raise ValueError(exp)
    return out


def baselines_delay(proto_path: str, root: str):
    """Heuristique et aléatoire évalués avec retard k = 0, 1, 3 (bruit medium), mêmes graines d'évaluation."""
    from .baselines import RandomPolicy
    proto = load_protocol(proto_path)
    ev = proto["evaluation"]
    env_cfg = EnvConfig().with_noise("medium")
    rows = []
    for k in (0, 1, 3):
        for name, pol in (("restore_if_alert", RestoreIfAlert(env_cfg.n_hosts)),
                          ("random", RandomPolicy(1 + 3 * env_cfg.n_hosts, seed=0))):
            env = DelayedAlerts(CyberDefenseEnv(env_cfg), k)
            for r in evaluate_env(env, pol, ev["n_episodes"], ev["eval_seed_base"]):
                rows.append({"exp": "delay", "kind": "baseline", "config": name, "noise": "medium",
                             "tag": f"k{k}", "seed": -1, "eval_seed": r["env_seed"], **r})
    os.makedirs(os.path.join(root, "delay"), exist_ok=True)
    write_csv(os.path.join(root, "delay", "baselines_delay.csv"), rows)
    return rows
