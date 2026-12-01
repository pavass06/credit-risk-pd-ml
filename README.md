# credit-risk-pd-ml

Benchmark reproductible de méthodes de machine learning pour la **probabilité de
défaut (PD)**, face à la régression logistique de référence.

Projet de dernière année, Centrale Marseille × EY (Quantitative Advisory
Services), 2026-2027.

> **Nouveau dans l'équipe ou de retour après une pause ?** Lire d'abord
> [`docs/POINT_EQUIPE.md`](docs/POINT_EQUIPE.md) : le sujet, l'état de l'art, les pièges et les
> prochaines étapes, en 10 minutes.

## Ce que fait le dépôt

Un seul protocole pour tous les modèles et tous les jeux de données :
même découpage (temporel quand les prêts sont datés), même prétraitement appris
sur le train, même choix de seuil sur la validation, mêmes métriques sur le test.

| Modèle | Clé | Famille | Statut |
|---|---|---|---|
| Régression logistique | `logit`, `logit_l2`, `logit_l1` | Référence | ✅ |
| LightGBM / XGBoost | `lgbm`, `xgb` | Arbres boostés | ✅ |
| Logistique bayésienne hiérarchique | `bayes_logit` | Bayésien | ✅ |
| TabPFN | `tabpfn` | Modèle de fondation tabulaire | 🧪 à valider sur GPU |
| GNN | — | Graphes | option, si données de liens |

| Dataset | Clé | Segment | Rôle |
|---|---|---|---|
| Lending Club 2007-2020 | `lending_club` | B2C | dataset de travail |
| Home Credit | `home_credit` | B2C | test |
| German Credit | `german` | B2C | peu de données |
| HMEQ | `hmeq` | B2C | test |
| SBA National | `sba` | B2B | test, daté |
| Taiwan Bankruptcy | `taiwan` | B2B | test, ratios financiers |

Métriques (5 axes) : discrimination (AUC + IC, Gini, KS), calibration (Brier, ECE,
pente), robustesse (AUC par année, PSI), explicabilité (coefficients, TreeSHAP),
incertitude (intervalles bayésiens). Détails : [`docs/protocole.md`](docs/protocole.md).

## Démarrage rapide

```bash
git clone https://github.com/pavass06/credit-risk-pd-ml.git && cd credit-risk-pd-ml
pip install -e ".[trees]"

pdbench run -d synthetic -m logit_l2 lgbm xgb    # aucune donnée à télécharger
pdbench run -d german -m logit logit_l2 lgbm     # German Credit se télécharge seul
pdbench benchmark                                # -> results/benchmark.md
pdbench plot -d german                           # ROC + fiabilité
```

Les autres bases se téléchargent toutes seules au premier usage, depuis l'UCI ou Kaggle
(`pdbench datasets` pour la liste, détails dans [`data/README.md`](data/README.md)).
Sur Colab : [`notebooks/00_quickstart_colab.ipynb`](notebooks/00_quickstart_colab.ipynb).

Options utiles :

```bash
pdbench run -d lending_club -m lgbm --max-rows 200000          # itération rapide
pdbench run -d lending_club -m lgbm --param n_trials=40        # recherche Optuna
pdbench run -d sba -m logit_l2 --threshold-metric cost --cost-fn 10 --cost-fp 1
pdbench run -d german -m bayes_logit --param draws=2000         # pip install -e ".[bayes]"
```

En Python :

```python
from pdbench import run
res = run("german", "lgbm")
res["test"]["auc"], res["top_features"]
```

## Structure

```
src/pdbench/
├── data/          chargeurs par dataset -> PDDataset (cible, date, groupe, variables sensibles)
├── split.py       train / val / test (temporel ou stratifié)
├── preprocessing.py  recettes "linear" et "tree", apprises sur le train
├── models/        logit.py, trees.py, bayes.py, tabpfn.py + registre
├── metrics.py     les métriques communes (une seule implémentation)
├── runner.py      le protocole complet pour un (dataset, modèle)
├── reporting.py   tableau de benchmark et graphiques
└── cli.py         la commande `pdbench`
results/           un JSON par (dataset, modèle), versionné = état du benchmark
notebooks/         démarrage Colab, exploration et illustrations
└── equipe/        notebooks de travail de l'équipe (archive, cellules intactes)
docs/              protocole, point d'équipe, reproduction du projet historique EY
CLAUDE.md          contexte pour Claude Code : décisions, carte du code, règles, pièges
```

Les notebooks de travail de l'équipe (LightGBM/XGBoost, TabPFN, logit bayésienne) sont
dans [`notebooks/equipe/`](notebooks/equipe/README.md), avec ce que chacun montre et ses limites.
Si vous travaillez avec Claude Code, il lit [`CLAUDE.md`](CLAUDE.md) au démarrage.

## Équipe

| Membre | Sujet |
|---|---|
| Julien | arbres boostés, framework |
| Antonin | datasets, deep learning tabulaire |
| Thomas | TabPFN |
| Martin | logistique bayésienne |
| Victorien | LightGBM, graphes |
| Zohra | benchmark, ouverture |

Contribuer : [`CONTRIBUTING.md`](CONTRIBUTING.md) (branches, Pull Requests, ajouter un modèle).

## Licence

Code sous licence MIT. Les jeux de données ne sont pas redistribués et restent
soumis à leurs propres licences.
