# Plan de l'étude 2 : DQN de base réglé, puis nouvelle ablation (écrit AVANT lancement)

Date de rédaction : 2 décembre 2026. Statut : **étude 2, décidée après avoir vu les résultats de l'étude 1**.
L'étude 1 (8 configurations x 3 bruits x graines 0 à 7, `configs/protocol.json`) reste inchangée et est rapportée
telle quelle. L'étude 2 ne la remplace pas : les deux sont présentées côte à côte.

## Motivation (constats de l'étude 1)
- Aucune configuration ne bat l'heuristique « restaurer si alerte » à bruit medium et high.
- Un DQN de base entraîné à bruit low atteint le niveau de l'heuristique à bruit medium, mais pas un agent entraîné à
  bruit high (expérience secondaire 1) : l'entraînement sous bruit élevé est le problème.
- Les hyperparamètres (γ = 0,9, lr = 3e-4, etc.) ont été réglés une seule fois, sur le DQN de base, avec une
  recherche limitée. Les courbes à bruit high montent encore à 3 000 épisodes.
- Question de l'étude 2 : **les trois améliorations aident-elles quand le DQN de base est mieux réglé ?**
  (Henderson et al., 2018 : les conclusions dépendent beaucoup du réglage.)

## Phase A : réglage du DQN de base (graines de validation)
- Algorithme réglé : DQN de base seul (D0U0P0). Les 8 configurations reçoivent ensuite les mêmes hyperparamètres.
- 12 jeux testés (fixés ici, dans `cyberdef/tuning.py`) : `ref` (témoin = étude 1), lr 1e-3, lr 1e-4, γ 0,95, γ 0,99,
  décroissance de ε sur 80 000 pas, mise à jour de la cible tous les 50 puis 1 000 pas, batch 128, lr 1e-3 + γ 0,95,
  réseau (256, 256), 6 000 épisodes.
- Bruits : medium et high. Graines d'entraînement 100, 101, 102. Évaluation de validation à ε = 0, 100 épisodes aux
  graines d'environnement 400000+ (distinctes de 200000+, réservées à l'évaluation finale). 72 runs.
- **Critère de choix, fixé d'avance** : pour chaque jeu, score = moyenne sur les deux bruits de
  (retour moyen − retour moyen du témoin) / |retour moyen du témoin|. Le jeu au meilleur score est retenu **seulement
  si son score dépasse 5 %** ; sinon on garde le témoin (`ref`). `python scripts/analyze_tuning.py` applique ce critère
  et écrit `results/tuning/winner.txt`. On ne choisit pas à la main.
- Limite connue : 3 graines par jeu donnent un classement bruité ; la marge de 5 % limite le risque de retenir un jeu
  au hasard, sans l'éliminer. Un seul facteur à la fois (plus une combinaison) : ce n'est pas une grille complète.

## Phase B : nouvelle ablation (protocole v2)
- `python scripts/make_protocol_v2.py` écrit `configs/protocol_v2.json` : hyperparamètres du jeu retenu, bruits medium
  et high, graines 0 à 7, mêmes graines d'évaluation (200000+) et mêmes références que l'étude 1.
- 8 configurations x 2 bruits x 8 graines = 128 runs, sortie dans `results/v2/campaign/` (jamais dans
  `results/campaign/`). Le protocole v2 ne sera plus modifié après son lancement.
- Analyse : `scripts/analyze_results.py` avec `--train/--eval/--out` pointant vers `results/v2/`.
- Si le jeu retenu est `ref`, l'étude 2 reprend les hyperparamètres de l'étude 1 : on le dit et on ne relance pas la phase B.

## Phase C (conditionnelle, non décidée) : réseau partageant ses poids entre les hôtes
Possible si la phase A n'améliore pas nettement les scores. Elle exigerait un nouveau composant (nouveau code et tests)
et sera décrite dans un plan séparé, avant tout lancement.

## Ce qu'on rapportera
Les deux études, les classements du réglage (y compris les jeux qui n'ont rien amélioré), et les intervalles de
confiance. Si l'étude 2 n'améliore rien, on le dit. L'étude 2 est présentée comme exploratoire et décidée après coup.
