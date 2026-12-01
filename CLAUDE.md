# CLAUDE.md — contexte pour Claude Code

## Le projet

Projet de fin d'études Centrale Marseille × EY (Quantitative Advisory Services), 2026-2027 :
le machine learning prédit-il la **probabilité de défaut (PD)** mieux que la régression
logistique, sans perdre l'explicabilité, la stabilité et des probabilités justes ?
Livrables EY : état de l'art, code reproductible, benchmark multi-métriques, analyses
d'explicabilité, recommandation « quelle méthode pour quel contexte », soutenance.
Équipe : Julien (arbres boostés + framework), Antonin (datasets + deep learning), Thomas
(TabPFN), Martin (logit bayésienne), Victorien (LightGBM + graphes), Zohra (benchmark).
Vulgarisation, état de l'art et prochaines étapes : [`docs/POINT_EQUIPE.md`](docs/POINT_EQUIPE.md).

## Décisions figées

- **4 modèles** : logit (référence), LightGBM / XGBoost, logit bayésienne hiérarchique,
  TabPFN. GNN seulement si des données de liens arrivent.
- **5 axes de métriques** : discrimination, calibration, robustesse, explicabilité, incertitude.
- **6 datasets** : Lending Club (base de travail), Home Credit, German, HMEQ (B2C) ;
  SBA, Taiwan (B2B).
- **Protocole** ([`docs/protocole.md`](docs/protocole.md)) : découpage temporel si les prêts sont
  datés (64/16/20, test = plus récent), stratifié sinon ; prétraitement appris sur le train
  seul ; seuil choisi sur la validation, appliqué tel quel au test ; graine 42.
- Un chiffre ne sort que de `pdbench`. Les notebooks d'équipe sont des archives.

## Carte du code (`src/pdbench/`)

| Fichier | Rôle |
|---|---|
| `config.py` | chemins (`PDBENCH_DATA`, `PDBENCH_RESULTS`), graine, tailles de découpage |
| `data/base.py` | `PDDataset` : cible `target`, `date_col`, `group_col`, `sensitive_cols` |
| `data/loaders.py` | un `load_xxx()` par base ; listes des fuites (`LC_LEAKAGE`…) |
| `data/download.py` | `SOURCES` : où télécharger chaque base (UCI, Kaggle) |
| `data/__init__.py` | registre `DATASETS` |
| `split.py` | découpage train / val / test, empreinte du test |
| `preprocessing.py` | recettes `linear` et `tree`, apprises sur le train |
| `models/` | `base.py` (interface `PDModel`, `@register`), `logit.py`, `trees.py`, `bayes.py`, `tabpfn.py` |
| `metrics.py` | **toutes** les métriques, une seule implémentation |
| `runner.py` | le protocole complet pour un couple (dataset, modèle) → JSON |
| `reporting.py` | tableau de benchmark, graphiques |
| `cli.py` | commande `pdbench` |

- **Ajouter un modèle** : une classe `PDModel` dans `models/`, décorée `@register("nom")`,
  importée dans `models/__init__.py`. Recette dans [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **Ajouter un dataset** : `load_xxx()` dans `loaders.py`, entrée dans `DATASETS` et dans
  `SOURCES`, ligne dans [`data/README.md`](data/README.md). Au chargement, seulement des
  transformations ligne à ligne.

## Commandes

```bash
python3 -m venv ~/.venvs/pdbench && source ~/.venvs/pdbench/bin/activate   # hors iCloud
pip install -e ".[trees,dev]"            # + ".[bayes]" (PyMC), ".[tabpfn]"
pre-commit install                       # nbstripout + ruff avant chaque commit
pytest -m "not slow" && ruff check src tests   # ce que lance la CI

export PDBENCH_DATA=$HOME/pdbench-data PDBENCH_RESULTS=/tmp/res   # hors du repo
pdbench datasets                         # bases, source, présentes ou non
pdbench download -d german taiwan        # téléchargement (UCI / Kaggle)
pdbench run -d german taiwan -m logit_l2 lgbm --n-boot 50
pdbench run -d lending_club -m lgbm --max-rows 100000 --param n_trials=30
pdbench benchmark                        # results/benchmark.md
pdbench plot -d german                   # ROC + fiabilité
```

Colab : [`notebooks/00_quickstart_colab.ipynb`](notebooks/00_quickstart_colab.ipynb), avec
`PDBENCH_DATA` qui pointe vers le Drive. Clés Kaggle et TabPFN : Secrets de Colab ou variables
d'environnement, chacun la sienne.

## Règles

- **Le repo est public.** Jamais de données (csv, parquet, xlsx), de document EY, d'email, de
  clé ou de jeton dans un commit. Avant chaque commit : `git diff --cached`, et chercher
  `tabpfn_sk_`, `hf_`, `token`, `password`, `@gmail`, `.csv`.
- Une branche par sujet (`feat/<prenom>-<sujet>`, `fix/…`, `chore/…`), puis une Pull Request
  avec le modèle `.github/PULL_REQUEST_TEMPLATE.md`. Jamais de push direct sur `main`.
- Les métriques vivent dans `src/pdbench/metrics.py` et nulle part ailleurs.
- Commits petits, en français. Identité : celle déjà configurée dans le repo.
- Notebooks d'équipe : dans `notebooks/equipe/`, cellules intactes, ligne dans son README.

## Projet historique EY (`ey_historique/`, local et privé)

Le projet d'origine fourni par EY (logit, arbre, SVM, XGBoost sur un extrait Lending Club de
159 611 prêts, script SAS, PDF). Il sert à comparer leurs résultats à `pdbench`. Il est **exclu de
git** et doit le rester : on ne le déplace pas, on ne copie pas son code ni son texte.
Comment refaire leur benchmark : [`docs/reproduire_historique.md`](docs/reproduire_historique.md).

## Pièges connus

- **Fuite d'information** : toute variable connue après l'octroi (remboursements,
  `last_fico_*`, `total_rec_int`, `debt_settlement_flag`…) gonfle l'AUC. Une AUC proche de 1
  signale une fuite, pas un bon modèle.
- Les médianes, bornes de winsorisation et normalisations s'apprennent **sur le train seul**.
- **`class_weight="balanced"` est interdit** : il fausse les probabilités, alors qu'une PD doit
  être calibrée.
- **Variables sensibles** (sexe, situation familiale, nationalité, État de résidence) : retirées
  par défaut. `--keep-sensitive` sert seulement à une analyse d'équité.
- `--param` va au **modèle**, pas au chargeur : `--param min_year=2018` est ignoré sans
  message. Pour filtrer une base, passer par Python (`run(..., dataset_kwargs={"min_year": 2018})`).
- Le fichier Kaggle `Loan_status_2007-2020Q3.gzip` est un CSV en clair (1,8 Go). Son
  chargement complet prend environ 5 Go de RAM.
- SBA en découpage temporel : le test tombe sur les millésimes 2006-2008 de la crise (défaut de
  10 % au train, 33 % au test), donc l'AUC de la logit baisse. HMEQ : les valeurs manquantes
  sont très prédictives, et l'imputation par la médiane les efface pour la logit.
- `bayes_logit` sur macOS : dès quelques milliers de valeurs en entrée (German compris),
  l'échantillonnage parallèle de PyMC plante (`EOFError`). Contournement : `--param chains=1`.
  Correctif à faire dans `models/bayes.py` : `pm.sample(..., mp_ctx="forkserver")`, testé et
  fonctionnel. PyMC n'a pas encore de version pour Python 3.15 : utiliser Python 3.12.
- **iCloud** : le repo est dans `~/Documents`, que iCloud synchronise. Garder les données et
  les résultats lourds hors du repo (`PDBENCH_DATA=$HOME/pdbench-data`). Se méfier des
  doublons « fichier 2.py » et des fichiers évincés du disque. Le venv aussi doit vivre hors de
  `Documents` (`~/.venvs/pdbench`) : iCloud remet sans cesse le drapeau `hidden` sur un `.venv`
  du repo, Python ≥ 3.13 ignore alors le `.pth` de l'installation éditable, et
  `import pdbench` échoue (`No module named 'pdbench'`).
- Un `pdbench download --force` interrompu laisse un fichier tronqué, que `pdbench` prend
  ensuite pour une base complète. Après une coupure, supprimer le dossier de la base et
  relancer le téléchargement.
