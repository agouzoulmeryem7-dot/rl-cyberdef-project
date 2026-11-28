# Projet de référence du groupe (à lire en premier)

Ce dossier est la **version commune** du mini-projet : environnement du RAR (celui du professeur, `cyberdef/env.py`,
inchangé) + DQN de base + Double / Dueling / PER (ton code, intégré dans `cyberdef/dqn.py` et
`cyberdef/replay_buffer.py`) + campagne d'expériences + script d'analyse.

## Installation (dans un dossier NEUF, pas dans ton clone git)
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```
Tous les tests doivent passer.

## À ne pas modifier
- `cyberdef/env.py` et les niveaux de bruit low / medium / high
- `configs/protocol.json` (protocole figé : la fiche interdit de le changer après avoir vu des résultats)

## Lancer la campagne (de zéro)
Aucun résultat de campagne n'est inclus : tu relances tout toi-même avec le notebook Kaggle.
1. Kaggle > Datasets > New Dataset : envoie ce zip. Crée un Notebook, ajoute le dataset en entrée.
2. Ouvre `notebooks/02_kaggle_campaign.ipynb` (Accelerator : None, Internet : On).
3. Exécute les cellules dans l'ordre : copie vers `/kaggle/working/proj`, `pytest` (tout doit passer),
   références (`scripts/run_baselines_campaign.py`), campagne (`scripts/run_campaign.py --workers 4`),
   puis `--collect` et le zip des résultats. Les runs terminés sont sautés en cas de coupure.
4. Quand c'est fini, dézippe les résultats dans ce dossier, puis :
```
python scripts/analyze_results.py
```
Les tableaux arrivent dans `results/tables/` et les figures dans `results/figures/`.
Durée : environ 2,5 h avec 4 cœurs pour les 120 runs.

## Pour en savoir plus
`README.md` (sections sur les variantes, la campagne, l'analyse, la déclaration d'usage d'un assistant d'IA).
Ton code Double / Dueling / PER reste crédité dans les en-têtes de fichiers ; garde la paternité dans git.
