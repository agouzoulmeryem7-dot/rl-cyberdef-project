"""Écrit configs/protocol_v2.json à partir du gagnant du réglage (results/tuning/winner.txt).
Étude 2 : 8 configurations x 2 bruits (medium, high) x graines 0-7, mêmes graines d'évaluation que l'étude 1.
  python scripts/make_protocol_v2.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cyberdef.campaign import load_protocol
from cyberdef.tuning import ALL_SETS

winner = open("results/tuning/winner.txt").read().strip()
p = json.load(open("configs/protocol.json", encoding="utf-8"))
for k, v in ALL_SETS[winner].items():
    p["dqn"][k] = list(v) if isinstance(v, tuple) else v
p["_comment"] = (f"PROTOCOLE ÉTUDE 2 (hyperparamètres réglés sur des graines de validation 100-102 / 400000+ ; jeu retenu : {winner}). "
                 "Décidé après l'étude 1. Ne plus modifier après avoir vu les résultats.")
p["noise_levels"] = ["medium", "high"]
p["seeds"] = list(range(8))
json.dump(p, open("configs/protocol_v2.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
load_protocol("configs/protocol_v2.json")        # validation
print("configs/protocol_v2.json écrit ; jeu retenu :", winner, ALL_SETS[winner])
