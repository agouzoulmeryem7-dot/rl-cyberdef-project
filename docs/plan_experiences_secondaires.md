# Plan des expériences secondaires (écrit AVANT leur lancement)

Date de rédaction : 27/11/2026. Statut : **exploratoire**. Ces expériences ont été décidées **après** avoir vu
les premiers résultats de la campagne principale (les agents perdent contre « restaurer si alerte » à bruit
medium et high). Elles s'ajoutent à l'étude, ne la remplacent pas, et ne modifient ni `cyberdef/env.py`,
ni `cyberdef/dqn.py`, ni `configs/protocol.json`. Elles sont à présenter comme telles dans le rapport.

Règles communes : mêmes hyperparamètres que la campagne, graines d'entraînement 0 à 4, évaluation à ε = 0
sur 100 épisodes aux graines 200000+ (les mêmes que la campagne). Unité statistique = la graine
(on moyenne d'abord les 100 épisodes). Intervalles de Student sur les graines (bootstrap en complément).
Configurations testées : `D0U0P0` (DQN de base) et `D1U1P1` (les trois améliorations) ; l'expérience 1 utilise
les 8. Tout résultat sera rapporté, favorable ou non.

## Expérience 1 : décalage de bruit (aucun réentraînement)
- **Question.** Un agent entraîné à un niveau de bruit reste-t-il bon quand le bruit change à l'évaluation ?
  Comparé à l'heuristique, qui n'apprend rien.
- **Méthode.** Recharger les 120 `model.pt` de la campagne, les évaluer aux 3 niveaux de bruit (3 x 3 matrice).
- **Sortie.** `results/secondary/shift/shift_eval.csv`, matrice des retours moyens (`shift_matrix.csv`).
- **Ce qu'on regarde.** La dégradation hors-diagonale par rapport à la diagonale, et par rapport à l'heuristique.
- **Script.** `python scripts/run_secondary_shift.py` (quelques minutes).

## Expérience 2 : démarrage guidé par l'heuristique
- **Question.** Pré-remplir le rejeu avec des transitions de l'heuristique réduit-il l'écart avec elle ?
- **Méthode.** Avant l'entraînement, 200 épisodes (10 000 transitions) joués par « restaurer si alerte »,
  avec 20 % d'actions aléatoires pour couvrir d'autres actions. Graines des démonstrations : 300000+ (disjointes
  de l'entraînement et de l'évaluation). Ensuite, entraînement normal, protocole inchangé.
- **Conditions.** bruit medium et high, `D0U0P0` et `D1U1P1`, 5 graines = 20 runs.
- **Comparaison.** Différence appariée par graine (chaud − froid), « froid » = les runs de la campagne.
- **Limite connue (fixée d'avance).** Le rejeu contient 50 000 transitions : les démonstrations en sortent
  après environ 1 000 épisodes. L'effet, s'il existe, peut donc être transitoire. Une variante qui garde les
  démonstrations ne fait pas partie de ce plan.
- **Script.** `python scripts/run_secondary.py --exp warmstart --workers 4`.

## Expérience 4 : alertes en retard
- **Question.** Quand les alertes arrivent avec k pas de retard, l'agent appris s'en sort-il mieux que
  l'heuristique, et Double/Dueling/PER changent-ils quelque chose ?
- **Méthode.** Wrapper `DelayedAlerts` : les blocs « alertes » et « moyenne glissante » sont retardés de k pas
  (k = 1 et 3 ; k = 0 est la campagne). L'état propre (isolé, patché) n'est pas retardé. Dynamique inchangée.
- **Conditions.** bruit medium, `D0U0P0` et `D1U1P1`, 5 graines, k = 1 et 3 = 20 runs.
- **Références.** Aléatoire et heuristique évalués avec le même retard (`baselines_delay.csv`).
- **Limite connue.** L'heuristique n'est pas adaptée au retard : elle réagit à une alerte déjà ancienne.
  Une dégradation forte de l'heuristique est donc attendue et ne prouve pas que l'agent est « bon ».
- **Script.** `python scripts/run_secondary.py --exp delay --workers 4`.

## Analyse
`python scripts/analyze_secondary.py` écrit `results/secondary/tables/` (CSV et `summary_secondary.txt`).
Aucune conclusion n'y est écrite : elle doit venir de l'interprétation des intervalles.

## Ce qu'on ne fera pas
Pas de changement des conditions, des graines ou des métriques après avoir vu les résultats secondaires.
Pas de sélection des résultats favorables. Avec 5 graines, un intervalle qui contient 0 se rapporte
comme « non distinguable du bruit », pas comme un effet.

## Temps estimé
Expérience 1 : quelques minutes. Expériences 2 et 4 : 40 runs, environ 650 s par run (mesuré sur la
campagne principale, PER plus lent) soit environ 2 heures avec 4 cœurs. Non mesuré sur ces expériences.
