# Protocole d'évaluation commun

Objectif du sujet EY : comparer les modèles « selon un protocole homogène ».
Ce protocole est **codé une seule fois** (`runner.py`, `metrics.py`) : un modèle
ajouté au registre est automatiquement évalué de la même façon que les autres.

## 1. Données et variables

- Cible : 1 = défaut, 0 = remboursé. Seuls les prêts terminés sont gardés.
- Variables connues **après l'octroi** retirées (fuites) : voir `LC_LEAKAGE`, et la
  même logique pour SBA (`ChgOffDate`, `ChgOffPrinGr`…).
- Variables **sensibles** retirées par défaut (sexe, situation familiale, État de
  résidence…). `--keep-sensitive` pour une analyse d'équité, jamais pour le benchmark.
- Colonnes à plus de 50 % de valeurs manquantes ou constantes **sur le train** retirées.

## 2. Découpage

| Cas | Train | Validation | Test |
|---|---|---|---|
| Dataset daté (Lending Club, SBA) | 64 % les plus anciens | 16 % suivants | 20 % les plus récents |
| Dataset non daté | 64 % | 16 % | 20 % (stratifié, graine 42) |

Le découpage temporel répond à l'axe **robustesse** : on prédit le futur avec le
passé, comme en production. L'empreinte `test_fingerprint` du JSON permet de
vérifier que deux personnes évaluent sur les mêmes lignes.

## 3. Prétraitement (appris sur le train uniquement)

- Modèles linéaires : médiane, winsorisation 1-99 %, standardisation, one-hot.
- Arbres / TabPFN : numérique brut (NaN gérés), catégoriel en codes entiers.

## 4. Entraînement

- La validation sert à l'early stopping (arbres) et au choix des hyperparamètres
  (`--param n_trials=30` lance Optuna sur la log-loss de validation).
- Pas de repondération des classes : une PD doit rester une probabilité calibrée.

## 5. Seuil de décision

Choisi sur la **validation** selon `--threshold-metric` (F2 par défaut, comme dans
les essais de l'équipe ; `cost` avec `--cost-fn 10 --cost-fp 1` pour une lecture
« coût »), puis appliqué tel quel au test.

## 6. Métriques (sur le test, une seule fois)

| Axe | Métriques |
|---|---|
| Discrimination | AUC (+ IC bootstrap 95 %), Gini, KS, AUC-PR |
| Calibration | Brier, log-loss, ECE, pente et constante de calibration, diagramme de fiabilité |
| Robustesse | AUC par année du test, écart-type de cette AUC, PSI train → test, écart AUC train/test |
| Explicabilité | top 20 des variables : \|coefficients\| (logit), contributions TreeSHAP (arbres), \|β\| a posteriori (bayésien) |
| Incertitude | largeur moyenne de l'intervalle à 90 % de la PD, couverture par classe de risque (bayésien) |
| Métier | seuil, rappel, précision, F2, coût moyen |

Lecture : deux modèles dont les IC d'AUC se chevauchent largement ne sont pas
départagés par l'AUC ; la calibration et la robustesse font alors la différence.

Note sur la couverture des intervalles bayésiens : l'intervalle ne couvre que
l'incertitude sur les paramètres, pas le bruit d'échantillonnage du taux observé.
Une couverture inférieure à 90 % sur de petites classes n'est donc pas alarmante
(analyse de Martin sur German Credit).

## 7. Traçabilité

Chaque JSON de `results/` contient les hyperparamètres, les tailles et taux de
défaut de chaque échantillon, les colonnes retirées, le commit git, la graine
et les versions des librairies.
