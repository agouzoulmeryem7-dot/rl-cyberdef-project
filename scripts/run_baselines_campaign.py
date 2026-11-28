"""Références (aléatoire, « restaurer si alerte ») aux 3 niveaux de bruit, sur les MÊMES graines
d'évaluation que les agents (>= 200000, 100 épisodes). Sortie au même format que les eval.csv des runs :
results/campaign/baselines/eval.csv  (fusionné ensuite par `run_campaign.py --collect`).

  python scripts/run_baselines_campaign.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cyberdef import CyberDefenseEnv, EnvConfig  # noqa: E402
from cyberdef.baselines import RandomPolicy, RestoreIfAlert  # noqa: E402
from cyberdef.campaign import EVAL_COLS, _write_csv, load_protocol  # noqa: E402
from cyberdef.evaluate import bootstrap_ci, evaluate_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.json"))
ap.add_argument("--out", default=os.path.join(ROOT, "results", "campaign", "baselines", "eval.csv"))
args = ap.parse_args()

proto = load_protocol(args.protocol)
ev = proto["evaluation"]
rows = []
for noise in proto["noise_levels"]:
    cfg = EnvConfig().with_noise(noise)
    n_actions = CyberDefenseEnv(cfg).action_space.n
    for name, policy in [("random", RandomPolicy(n_actions, seed=0)), ("restore_if_alert", RestoreIfAlert(cfg.n_hosts))]:
        res = evaluate_policy(policy, cfg, ev["n_episodes"], seed_base=ev["eval_seed_base"])
        rows += [{"kind": "baseline", "config": name, "noise": noise, "seed": 0, "eval_seed": r["env_seed"],
                  "use_double": "", "use_dueling": "", "use_per": "", **r} for r in res]
        m, lo, hi = bootstrap_ci([r["return"] for r in res])
        print(f"[{noise:6s}] {name:17s} retour moyen {m:8.2f}  IC95% [{lo:.2f}, {hi:.2f}]")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
_write_csv(args.out, EVAL_COLS, rows)
print(f"Écrit : {args.out}")
