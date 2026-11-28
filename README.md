# Apprentissage par renforcement appliqué à la cyberdéfense

Mini-projet — Master AIDC, FST Béni Mellal.

Ce projet étudie l'utilisation de l'apprentissage par renforcement pour la défense automatisée d'un réseau informatique dans un environnement simulé. Les expériences sont réalisées dans un cadre strictement défensif.

**Variation étudiée par le groupe :** sensibilité au bruit des alertes de sécurité (faux positifs et faux négatifs), en évaluant conjointement la sécurité du réseau et la disponibilité des services.

## 1. État d'avancement du projet

| Composante | État |
|---|---|
| Environnement de cyberdéfense simulé | Implémenté |
| Politiques de référence aléatoire et heuristique | Implémentées et évaluées |
| DQN de base | Implémenté et entraîné |
| Étude initiale multi-graines du DQN | 4 graines d'entraînement (0, 1, 2, 3) |
| Double DQN, Dueling DQN, PER (`use_double`, `use_dueling`, `use_per`) | Intégrés au DQN (code de Meryem), tests dans `tests/test_dqn_variants.py` |
| Protocole figé et campagne (8 configs × 3 bruits × 5 graines) | Prêts à lancer (`configs/protocol.json`, `scripts/run_campaign.py`) |
| Analyse statistique (IC bootstrap, effets des composants) | À réaliser (`scripts/analyze_results.py`) |

Les résultats initiaux du DQN restent préliminaires. À ce stade, le DQN de base n'a pas démontré de meilleures performances que la politique heuristique de référence.

## 2. Installation

Version de Python recommandée : 3.12.

Créer et activer un environnement virtuel :

```bash
python -m venv .venv
```

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances du projet :

```bash
pip install -r requirements.txt
pip install torch pandas matplotlib
```

(Sous Windows sur ARM64, PyTorch peut ne pas être disponible : lancez alors la campagne sur Kaggle, voir §9.)

## 3. Tests et évaluation des politiques de référence

Exécuter l'ensemble des tests :

```bash
python -m pytest -q
```

Tous les tests doivent passer (environnement, DQN de base, variantes, campagne).

Générer les résultats des politiques de référence :

```bash
python scripts/run_baselines.py
```

Cette commande génère le fichier `results/baselines.csv`.

Deux politiques de référence sont utilisées :

- `RandomPolicy` : sélectionne les actions de manière aléatoire.
- `RestoreIfAlert` : applique une politique heuristique de restauration lorsqu'une alerte est détectée.

## 4. Description de l'environnement

L'environnement simule un réseau composé de :

- 12 hôtes ;
- 37 actions discrètes ;
- 48 caractéristiques d'observation ;
- un horizon maximal de 50 étapes par épisode.

Les principales actions de défense sont :

- **Isoler :** déconnecte un hôte du réseau jusqu'à sa restauration.
- **Restaurer :** nettoie un hôte infecté, supprime son isolement et le remet en service. L'hôte reste indisponible pendant une étape.
- **Patcher :** réduit la probabilité d'infection à l'aide du paramètre `patch_factor`, sans garantir une immunité totale.
- **Ne rien faire :** ne déclenche aucune action défensive.

La disponibilité à une étape est calculée comme suit :

`1 - (nombre d'hôtes isolés ou en cours de restauration / nombre total d'hôtes)`.

L'environnement prend en charge trois niveaux de bruit des alertes : `low`, `medium` et `high`. Les taux de faux positifs et de faux négatifs varient conjointement dans le protocole expérimental actuel. Leurs valeurs restent provisoires jusqu'à la validation définitive du protocole.

## 5. Métriques d'évaluation

Les politiques sont évaluées sans exploration (`epsilon = 0` pour le DQN).

Les principales métriques enregistrées sont :

- `return` : récompense cumulée au cours d'un épisode ;
- `final_infected_frac` : proportion finale d'hôtes infectés ;
- `peak_infected_frac` : proportion maximale d'hôtes infectés pendant l'épisode ;
- `availability` : disponibilité des services ;
- `healthy_unavailable_mean` : nombre moyen d'hôtes sains indisponibles ;
- `healthy_isolations` : nombre d'isolations injustifiées d'hôtes sains ;
- `healthy_restorations` : nombre de restaurations effectuées sur des hôtes sains.

Ces métriques permettent d'étudier le compromis entre la sécurité du réseau et la disponibilité des services.

## 6. Conventions expérimentales

- Les paramètres de récompense et la configuration de l'environnement sont définis dans `EnvConfig`, dans `cyberdef/env.py`.
- Plusieurs graines d'entraînement sont utilisées afin d'étudier la variabilité des résultats entre différentes exécutions.
- Les premières évaluations ont utilisé des graines d'environnement à partir de `100000`.
- Une évaluation finale indépendante devra utiliser de nouvelles graines à partir de `200000`, après la fixation des hyperparamètres et la sélection du modèle.
- L'évaluation du DQN utilise une politique gloutonne (`epsilon = 0`).
- L'environnement termine actuellement les épisodes par troncature à l'horizon configuré ; `terminated` reste toujours égal à `False`.

## 7. Démarche expérimentale

1. **Environnement et politiques de référence :** implémentation et validation de l'environnement simulé, puis évaluation des politiques aléatoire et heuristique.
2. **DQN de base :** entraînement du DQN initial, analyse de sa courbe d'apprentissage et étude préliminaire sur plusieurs graines.
3. **Améliorations du DQN :** implémentation et comparaison de Double DQN, Dueling DQN et Prioritized Experience Replay.
4. **Analyse expérimentale :** réalisation des études d'ablation, comparaison des configurations sur plusieurs graines et analyse de l'influence du bruit des alertes sur la sécurité et la disponibilité.

## 8. Reproductibilité

Les résultats expérimentaux sont enregistrés dans des fichiers CSV et JSON dans le répertoire `results/`. Les configurations d'entraînement, les graines utilisées et les protocoles d'évaluation doivent être documentés afin de permettre la reproduction et la comparaison équitable des expériences.

Les conclusions présentées doivent refléter fidèlement les résultats obtenus, y compris les résultats négatifs ou non concluants.

## 9. Les trois améliorations de DQN

Elles s'activent par trois drapeaux de `DQNConfig` ; tous à `False` = DQN de base de la semaine 1
(vérifié par un test qui rejoue la courbe de validation de la semaine 1 à l'identique).

| Drapeau | Effet | Où |
|---|---|---|
| `use_double` | cible `r + γ·Q_cible(s', argmax_a Q_principal(s', a))` : le réseau principal choisit l'action, le réseau cible l'évalue | `DQNAgent.bellman_target` |
| `use_dueling` | `Q = V + (A − moyenne(A))` sur un tronc commun 128-128 | `DuelingQNetwork` |
| `use_per` | tirage ∝ `p^α`, poids d'importance `(N·P)^−β / max`, β de 0.4 vers 1, priorité maximale pour les nouvelles transitions | `PrioritizedReplayBuffer` |

Le code des trois briques vient de Meryem (`cyberdef/agent.py` et `cyberdef/replay_buffer.py` de son dépôt),
intégré à l'agent de la semaine 1 (réseau, `reward_scale`, `learning_starts`, graines inchangés).
Code des configurations = bits (Double, Dueling, PER) : `D0U0P0` DQN de base, `D1U0P0` Double, `D0U1P0` Dueling,
`D0U0P1` PER, `D1U1P1` les trois.

## 10. Campagne d'expériences (tout relancer)

Le protocole est figé dans `configs/protocol.json` : 8 configurations × 3 niveaux de bruit × graines 0–4,
mêmes hyperparamètres partout, 3000 épisodes, évaluation à ε = 0 sur 100 épisodes aux graines 200000+
(les mêmes pour les agents et les références). Les graines d'entraînement sont `graine × 10000 + épisode`.

```bash
python -m pytest -q                                    # 1. tout doit passer
python scripts/run_campaign.py --smoke                 # 2. essai rapide (résultats dans results/smoke, JAMAIS à analyser)
python scripts/run_baselines_campaign.py               # 3. références (aléatoire, restaurer si alerte)
python scripts/run_campaign.py --noise medium --workers 4   # 4. 40 runs ; relancer la même commande après une coupure
python scripts/run_campaign.py --noise low high --workers 4
python scripts/run_campaign.py --collect               # 5. résultats bruts plats
```

Chaque run écrit `results/campaign/<bruit>/<config>/seed_<k>/{training.csv, eval.csv, model.pt, meta.json, done.json}` ;
`--collect` produit `results/campaign_training_curves.csv` (courbes brutes de tous les entraînements) et
`results/campaign_eval.csv` (évaluations des agents et des références, colonne `kind`).
Un run terminé n'est jamais refait ; un run interrompu est recommencé. Le notebook
`notebooks/02_kaggle_campaign.ipynb` fait ces étapes sur Kaggle.

**Règle du protocole :** ne rien modifier dans `configs/protocol.json`, `cyberdef/env.py` ni les niveaux de bruit
après avoir vu des résultats. Le hash du protocole est enregistré dans chaque run ; reprendre avec un
protocole différent est refusé.

## 10 bis. Analyse des résultats

```bash
python scripts/run_campaign.py --collect     # fusionne les runs (voir §10)
python scripts/analyze_results.py            # tableaux -> results/tables, figures -> results/figures
```

Sorties : `final_performance`, `baselines`, `vs_heuristic`, `component_effects` (CSV + LaTeX), `summary.txt`,
`learning_curves_<bruit>.png`, `final_returns.png`, `component_effects.png`, `security_availability.png`,
`noise_effect.png`. L'unité statistique est la **graine** (les 100 épisodes d'évaluation d'un run sont moyennés
d'abord) ; IC de Student et bootstrap sur les graines ; différence avec « restaurer si alerte » appariée sur les
mêmes graines d'évaluation ; effets des composants et interactions du plan 2^3 calculés graine par graine.
`summary.txt` est un résumé automatique : à relire, jamais à recopier sans interprétation.

## 11. Contributions et usage d'outils d'IA

À compléter par le groupe (journal des contributions exigé par la fiche). Éléments à déclarer :
Double DQN / Dueling / PER : Meryem ; environnement, DQN de base, note de cadrage, intégration et campagne :
voir l'historique git. Un assistant d'IA a aidé pour l'intégration, la campagne et les tests : à déclarer dans le
rapport, et chacun doit pouvoir expliquer chaque ligne de ce qu'il rend.
