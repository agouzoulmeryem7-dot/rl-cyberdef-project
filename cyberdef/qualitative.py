"""Analyse qualitative : QUE FAIT la politique (agent ou heuristique), épisode par épisode ?

On lit l'état caché de l'environnement (hôtes réellement infectés / isolés / patchés) AVANT chaque action pour dire si
l'action visait un hôte infecté ou sain. Cet état n'est jamais donné à l'agent : il sert seulement à décrire son
comportement. Les comptes sont des nombres d'actions par épisode (horizon = 50 pas)."""
from __future__ import annotations

import numpy as np

from .baselines import RestoreIfAlert
from .env import ISOLATE, PATCH, RESTORE, CyberDefenseEnv, EnvConfig

COUNT_KEYS = ("noop", "restore_infected", "restore_healthy", "isolate_infected", "isolate_healthy",
              "isolate_repeat", "patch", "patch_repeat")


def profile_policy(env_cfg: EnvConfig, policy, seed_base: int, n_episodes: int = 100, reference=None):
    """Une ligne par épisode : comptes d'actions, accord avec l'heuristique, alertes ignorées, et métriques de l'épisode."""
    env = CyberDefenseEnv(env_cfg)
    n = env_cfg.n_hosts
    ref = reference or RestoreIfAlert(n)
    rows = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + k)
        cnt = dict.fromkeys(COUNT_KEYS, 0)
        agree = ref_acts = ref_acts_noop = steps = inf_sum = 0
        done = False
        while not done:
            a = int(policy(obs))
            r = int(ref(obs))
            if a == 0:
                cnt["noop"] += 1
            else:
                kind, host = divmod(a - 1, n)
                if kind == RESTORE:
                    cnt["restore_infected" if env.infected[host] else "restore_healthy"] += 1
                elif kind == ISOLATE:
                    if env.isolated[host]:
                        cnt["isolate_repeat"] += 1
                    else:
                        cnt["isolate_infected" if env.infected[host] else "isolate_healthy"] += 1
                else:
                    assert kind == PATCH
                    cnt["patch_repeat" if env.patched[host] else "patch"] += 1
            agree += int(a == r)
            if r != 0:
                ref_acts += 1
                ref_acts_noop += int(a == 0)
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            inf_sum += info["n_infected"]
            done = term or trunc
        m = info["episode_metrics"]
        rows.append({"env_seed": seed_base + k, **cnt,
                     "agree_frac": agree / steps,
                     "ignored_alert_frac": (ref_acts_noop / ref_acts) if ref_acts else float("nan"),
                     "mean_infected": inf_sum / steps / n,
                     "return": m["return"], "availability": m["availability"],
                     "final_infected_frac": m["final_infected_frac"],
                     "healthy_isolations": m["healthy_isolations"], "healthy_restorations": m["healthy_restorations"]})
    return rows
