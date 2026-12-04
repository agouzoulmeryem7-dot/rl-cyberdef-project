"""Expérience secondaire 1 : décalage de bruit. AUCUN réentraînement.

Recharge les model.pt de la campagne (results/campaign/<bruit_train>/<config>/seed_<k>/model.pt) et les
évalue (ε = 0, graines 200000+, comme la campagne) sous chacun des 3 niveaux de bruit.
Prérequis : la campagne principale est terminée et results/campaign/ est présent (avec les model.pt).
  python scripts/run_secondary_shift.py
Sortie : results/secondary/shift/shift_eval.csv
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef import NOISE_LEVELS
from cyberdef.campaign import load_protocol
from cyberdef.dqn import DQNAgent
from cyberdef.env import CyberDefenseEnv, EnvConfig
from cyberdef.extensions import evaluate_env
from cyberdef.secondary import write_csv

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default="configs/protocol.json")
ap.add_argument("--campaign", default="results/campaign")
ap.add_argument("--out", default="results/secondary/shift/shift_eval.csv")
a = ap.parse_args()
ev = load_protocol(a.protocol)["evaluation"]

paths = sorted(glob.glob(os.path.join(a.campaign, "*", "D*U*P*", "seed_*", "model.pt")))
if not paths:
    sys.exit("Aucun model.pt trouvé : lance d'abord la campagne principale (results/campaign/).")
rows = []
for p in paths:
    m = re.search(r"[/\\](low|medium|high)[/\\](D\dU\dP\d)[/\\]seed_(\d+)[/\\]model\.pt$", p)
    train_noise, code, seed = m.group(1), m.group(2), int(m.group(3))
    agent = DQNAgent.from_checkpoint(p, seed=seed)
    for eval_noise in NOISE_LEVELS:
        env = CyberDefenseEnv(EnvConfig().with_noise(eval_noise))
        for r in evaluate_env(env, agent.greedy_policy(), ev["n_episodes"], ev["eval_seed_base"]):
            rows.append({"exp": "shift", "kind": "agent", "config": code, "train_noise": train_noise,
                         "eval_noise": eval_noise, "seed": seed, "eval_seed": r["env_seed"], **r})
    print("évalué", train_noise, code, seed, flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
write_csv(a.out, rows)
print("écrit", a.out, len(rows), "lignes pour", len(paths), "modèles")
