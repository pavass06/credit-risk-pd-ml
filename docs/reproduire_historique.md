# Reproduire le benchmark historique d'EY avec `pdbench`

EY nous a transmis un projet d'étudiants antérieur : logit, arbre, SVM et XGBoost sur un extrait
de Lending Club. Ces fichiers sont **privés** : ils restent en local dans `ey_historique/`, qui est
exclu de git. Cette page décrit leur démarche avec nos mots, sans leur code, et explique comment
s'en approcher avec `pdbench`.

## Leur démarche, en résumé

| Étape | Leur choix |
|---|---|
| Données | Extrait Lending Club de 159 611 prêts terminés, émis de juillet 2018 à septembre 2020, avec 20,1 % de défaut (`Charged Off`) |
| Nettoyage | Colonnes à plus de 50 % de valeurs manquantes supprimées. Lignes supprimées quand leur variable manquante l'était rarement : il reste 157 831 prêts. Imputation (médiane, moyenne, plus proches voisins) et traitement des valeurs extrêmes, **calculés sur toute la base** |
| Variables | Regroupement de modalités (grade en A / B / C / D et plus, motif en 3 groupes), mois d'émission gardé comme variable, sélection par Lasso, contrôle de colinéarité (VIF), discrétisation en SAS pour la logit |
| Découpage | Aléatoire, 70 % train / 30 % test, sans échantillon de validation |
| Modèles | Logit, arbre de classification, SVM (C = 1 et C = 10), XGBoost (en régression sur la cible 0/1, grille d'hyperparamètres) |
| Seuil | Celui qui maximise TPR − FPR (Youden), **choisi sur le test** |
| Métriques | AUC, Gini, matrice de confusion, rapport de classification ; SHAP, LIME et ALE pour XGBoost |

**Leurs résultats (AUC test)** : logit 0,715, arbre entre 0,697 et 0,706, SVM entre 0,622 et 0,643,
XGBoost 0,744.

**Ce qui pose problème dans leur protocole** :

- Plusieurs variables connues **après** l'octroi sont restées dans la sélection : `total_rec_int`
  (intérêts déjà remboursés, utilisée par leur XGBoost), `total_pymnt_inv`,
  `last_fico_range_low` et `debt_settlement_flag`. Le grade, traduction directe du taux, est
  aussi gardé. `pdbench` retire toutes ces colonnes (`LC_LEAKAGE`).
- L'imputation et les bornes des valeurs extrêmes sont apprises sur toute la base. Elles devraient
  l'être sur le train seul.
- Le seuil est choisi sur le test, donc les métriques à seuil sont optimistes.
- XGBoost est entraîné en régression, et ses sorties ne sont pas des probabilités.
- Le mois d'émission sert de variable, alors que le découpage est aléatoire.

## Ce qu'on peut faire aujourd'hui

Le chargeur accepte `min_year`. On le passe en Python, avec un découpage stratifié pour se placer
dans les mêmes conditions qu'EY :

```python
from pdbench import run

for split in ["stratified", "temporal"]:
    for model in ["logit_l2", "lgbm"]:
        run("lending_club", model, split=split, dataset_kwargs={"min_year": 2018},
            n_boot=50, tag=f"hist_{split}")
```

**Attention : en ligne de commande, `--param min_year=2018` ne filtre rien.** `--param` va au
modèle, pas au chargeur. Le paramètre est ignoré sans message (il apparaît dans les `params` du
modèle dans le JSON), et le run porte sur toute la base.

Résultats obtenus le 1er décembre 2026, sur la base Kaggle complète filtrée avec `min_year=2018`
(276 685 prêts, 21,9 % de défaut), n_boot = 50 :

| Découpage | Modèle | AUC test [IC 95 %] | Brier | ECE |
|---|---|---|---|---|
| stratifié | `logit_l2` | 0,718 [0,714 ; 0,722] | 0,154 | 0,009 |
| stratifié | `lgbm` | 0,741 [0,736 ; 0,745] | 0,149 | 0,006 |
| temporel | `logit_l2` | 0,701 [0,695 ; 0,705] | 0,127 | 0,073 |
| temporel | `lgbm` | 0,728 [0,722 ; 0,733] | 0,124 | 0,072 |

**Lecture** :

- En découpage stratifié, on retrouve l'ordre de grandeur d'EY : 0,718 contre 0,715 pour la logit,
  0,741 contre 0,744 pour le modèle boosté. Et cela **sans** leurs variables qui fuient.
- En découpage temporel, l'AUC perd 0,013 à 0,016 point : le futur est plus dur à prédire. Le taux
  de défaut tombe aussi de 24 % (train) à 15 % (test), parce que les prêts récents n'ont pas encore
  eu le temps de faire défaut. D'où l'ECE plus élevé.
- Le gain des arbres sur la logit (+0,023 à +0,027 d'AUC) est net : les intervalles ne se
  chevauchent pas.

## Les écarts qui restent entre leur protocole et le nôtre

| Point | EY | `pdbench` |
|---|---|---|
| Période | juillet 2018 à septembre 2020 | `min_year=2018` : janvier 2018 à 2020 (276 685 prêts). Sur la fenêtre exacte d'EY, notre base compte 165 901 prêts à 20,3 % de défaut, contre 159 611 à 20,1 % |
| Découpage | 70 / 30 aléatoire | 64 / 16 / 20, stratifié ou temporel |
| Prétraitement | appris sur toute la base | appris sur le train |
| Variables | Lasso + discrétisation, quelques fuites | toutes les variables connues à l'octroi, sans `grade` ni variables sensibles |
| Seuil | Youden sur le test | F2 (ou coût) sur la validation |
| XGBoost | régression (MSE) | classification (log-loss), early stopping sur la validation |

## Ce qu'il faudrait ajouter au framework

1. **Une option CLI pour les paramètres du chargeur**, par exemple `--data-param min_year=2018`,
   transmise à `dataset_kwargs`. Il faudrait aussi qu'un `--param` inconnu du modèle lève une
   erreur au lieu d'être ignoré.
2. **Un filtre au mois près** dans `load_lending_club` (`min_date="2018-07"`, `max_date="2020-09"`),
   pour coller à leur fenêtre. `min_year` ne coupe qu'à l'année.
3. **Leur fichier exact**, si EY le fournit (`data_projet.xlsx`). Le chargeur accepte déjà ce
   nom, mais il passe après le fichier Kaggle : il faudrait le placer seul dans un dossier privé,
   désigné par `PDBENCH_DATA`, et ne jamais le commiter. Ce cas n'a pas été testé, car le fichier
   n'est pas dans `ey_historique/` (seuls les notebooks y sont).
4. Pour quantifier l'effet des fuites (et l'expliquer à EY), une variante qui réintroduit
   leurs variables post-octroi, à lancer avec `--tag` et à ne jamais mettre dans le benchmark.
