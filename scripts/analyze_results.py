"""Analyse statistique et graphes de la campagne (étape 6).

  python scripts/run_campaign.py --collect          # d'abord : fusionne les runs en 2 CSV
  python scripts/analyze_results.py                 # puis : tableaux dans results/tables, figures dans results/figures

Produit : final_performance, baselines, vs_heuristic, component_effects (CSV + LaTeX), summary.txt,
learning_curves_<bruit>.png, final_returns.png, component_effects.png, security_availability.png, noise_effect.png.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cyberdef.analysis import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", default=os.path.join(ROOT, "results", "campaign_training_curves.csv"))
ap.add_argument("--eval", default=os.path.join(ROOT, "results", "campaign_eval.csv"))
ap.add_argument("--out", default=os.path.join(ROOT, "results"))
args = ap.parse_args()
print(run(args.train, args.eval, args.out))
print(f"\nTableaux : {args.out}/tables | Figures : {args.out}/figures")
