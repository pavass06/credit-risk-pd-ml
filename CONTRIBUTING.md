# Contribuer

## Installation (une fois)

```bash
git clone https://github.com/pavass06/credit-risk-pd-ml.git
cd credit-risk-pd-ml
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -e ".[trees,dev]"          # + ".[bayes]" pour PyMC, ".[tabpfn]" pour TabPFN
pre-commit install                     # nettoie les sorties des notebooks et lint avant chaque commit
pytest -m "not slow"                   # doit être vert
```

Repo dans un dossier synchronisé (iCloud, OneDrive) ? Créer le venv ailleurs, par exemple
`python -m venv ~/.venvs/pdbench` : la synchronisation peut cacher des fichiers du `.venv`, et
`import pdbench` échoue alors.

## Règles

1. **Jamais de push sur `main`.** Une branche par sujet : `feat/<prenom>-<sujet>`
   (ex. `feat/thomas-tabpfn`, `fix/julien-lc-leakage`).
2. **Une Pull Request** par branche, relue par au moins une personne.
   La CI (tests + lint) doit être verte.
3. **Aucune donnée, aucun PDF, aucun document EY** dans le dépôt : il est public.
   Les données se téléchargent toutes seules en local (voir `data/README.md`).
4. Les métriques ne se recodent pas dans les notebooks : on utilise `pdbench.metrics`.
   Si une métrique manque, on l'ajoute là (avec un test), pour tout le monde.
5. `git pull` avant de commencer à travailler.

```bash
git checkout main && git pull
git checkout -b feat/<prenom>-<sujet>
# ... travail ...
git add -p
git commit -m "trees: early stopping sur la log-loss"
git push -u origin feat/<prenom>-<sujet>
# puis ouvrir la Pull Request sur GitHub
```

## Ajouter un modèle (≈ 20 lignes)

Créer `src/pdbench/models/mon_modele.py` :

```python
import numpy as np
from pdbench.models.base import PDModel, register

@register("mon_modele")
class MonModele(PDModel):
    preprocessing = "tree"          # ou "linear" (standardisé + one-hot)

    def fit(self, X, y, X_val=None, y_val=None, groups=None, groups_val=None):
        self.model_ = ...           # X : DataFrame float32 déjà prétraité
        return self

    def predict_proba(self, X, groups=None):
        return ...                  # vecteur 1D de PD

    # optionnel : explain(X) -> pd.Series d'importances ; predict_interval(X) -> (lo, hi)
```

L'importer dans `src/pdbench/models/__init__.py`, puis :
`pdbench run -d german -m mon_modele`. Il est évalué exactement comme les autres.

## Ajouter un dataset

Écrire `load_xxx()` dans `src/pdbench/data/loaders.py` qui renvoie un `PDDataset`
(cible `target` 0/1, `date_col` si les prêts sont datés, `sensitive_cols`), l'ajouter
à `DATASETS` dans `data/__init__.py`, ajouter sa source dans `data/download.py` (`SOURCES`),
et la documenter dans `data/README.md`.
Seules des transformations ligne à ligne au chargement : tout ce qui s'apprend
(imputation, normalisation) se fait après le découpage.

## Notebooks

Les notebooks servent à explorer et à illustrer, pas à porter le code commun.
Les sorties et les métadonnées Colab (nom, identifiant Google) sont effacées
automatiquement au commit (`nbstripout`, après `pre-commit install`).

| Où | Quoi | Nommage |
|---|---|---|
| `notebooks/` | notebooks qui utilisent `pdbench` (démo, illustrations pour la soutenance) | `NN_sujet_prenom.ipynb` (ex. `01_shap_lending_club_julien.ipynb`) |
| `notebooks/equipe/` | travail personnel apporté tel quel (brouillons, essais hors `pdbench`) | `prenom_sujet.ipynb` (ex. `thomas_tabpfn.ipynb`) |

Pour un notebook d'équipe : ne pas réécrire ses cellules, retirer toute clé avant de le
copier (remplacer par `COLLER_VOTRE_TOKEN_ICI`), ne jamais y joindre de données, et ajouter
une ligne dans [`notebooks/equipe/README.md`](notebooks/equipe/README.md) (auteur, dataset,
résultats lisibles, module `pdbench` équivalent, points d'attention). Ses chiffres restent
indicatifs : seuls ceux de `pdbench` entrent dans le benchmark.
