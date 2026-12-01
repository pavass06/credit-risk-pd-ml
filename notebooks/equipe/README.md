# Notebooks de l'équipe (archive de travail)

Ces notebooks ont été récupérés sur le Drive de l'équipe le 1er décembre 2026. Ils sont gardés
**tels quels** : aucune cellule n'a été modifiée. Seules les sorties et les métadonnées Colab
(nom de l'auteur, identifiant Google, lien Drive) sont effacées au commit, parce que le repo est
public. Pour retrouver les graphiques, il faut relancer le notebook.

**Ce sont des archives de travail, pas des résultats de référence.** Chaque notebook a son propre
découpage, son propre seuil et ses propres métriques. Les chiffres ci-dessous ne se comparent donc
ni entre eux ni avec le benchmark. Les chiffres de référence sortent de `pdbench`
(`pdbench run`, puis `pdbench benchmark`).

## Contenu

| Notebook | Auteur | Ce qu'il fait | Dataset | Résultats lus dans le notebook | Équivalent `pdbench` |
|---|---|---|---|---|---|
| [`victorien_lgbm_clean.ipynb`](victorien_lgbm_clean.ipynb) | Victorien | Version propre de la pipeline : `Vulcain` (nettoyage), `Neptune` (LightGBM, grille d'hyperparamètres, seuil choisi sur la validation, SHAP natif + permutation) | Extrait Lending Club `Datos.csv` (Drive) | Aucun : le notebook n'a pas de sorties | `load_lending_club` (`data/loaders.py`), `lgbm` (`models/trees.py`), `metrics.py` |
| [`victorien_brouillon_lgbm_xgb.ipynb`](victorien_brouillon_lgbm_xgb.ipynb) | Victorien | Brouillon en trois versions : LightGBM par grille, XGBoost par grille, puis LightGBM réglé par Optuna en validation croisée (règle « 1 erreur standard », seuil sur les prédictions out-of-fold, IC bootstrap, comparaison à une logit) | Extrait Lending Club `Datos.csv` (taille différente selon les runs) | LightGBM par grille (critère coût, 153 022 prêts, 15,3 % de défaut) : AUC 0,7016, Brier 0,2131. XGBoost (critère F2, 37 810 prêts) : AUC 0,7074. LightGBM + Optuna (158 421 prêts) : AUC 0,7070 [0,7001 ; 0,7151], Brier 0,1201 ; logit sur le même test : AUC 0,6995 | `lgbm`, `xgb`, `--param n_trials=…` (Optuna sur la log-loss de validation) |
| [`thomas_tabpfn.ipynb`](thomas_tabpfn.ipynb) | Thomas | `NeptuneTabPFN` : même rôle que `Neptune` avec `TabPFNClassifier` (poids TabPFN-3.5, GPU T4 sur Colab). Recherche sur la structure et le post-traitement, seuil choisi sur la validation, SHAP approché + permutation | Extrait Lending Club `Datos.csv` (227 214 prêts, 18,7 % de défaut) | Contexte TabPFN de 10 000 lignes sur 145 416 (6,9 % du fit). Test : AUC 0,7142, AUC-PR 0,3601, Brier 0,1380, F2 0,5749 | `tabpfn` (`models/tabpfn.py`, paramètre `max_train`) |
| [`martin_logit_bayesienne_german.ipynb`](martin_logit_bayesienne_german.ipynb) | Martin | Logit classique contre logit bayésienne hiérarchique (constante par motif de prêt, PyMC/NUTS). Diagnostics de convergence, incertitude par client, marge de conservatisme, couverture des intervalles, test « peu de données » | German Credit (UCI, 1 000 prêts) | Test de 300 prêts : AUC 0,782 (classique) contre 0,784 (bayésienne), Brier 0,165 contre 0,163. Validation croisée à 5 blocs : AUC 0,772 contre 0,778. Avec 100 prêts d'apprentissage : AUC 0,708 contre 0,722, Brier 0,295 contre 0,206. R-hat max 1,006, ESS min 1 102, 0 divergence | `bayes_logit` (`models/bayes.py`), `load_german` |

## Points d'attention

**Nettoyage de Victorien (`Vulcain`)**, repris dans les trois notebooks Lending Club :

- La winsorisation (`handle_outliers`) et l'imputation par la médiane (`impute_missing`) sont
  calculées sur **toute la base, avant le découpage**. Une information du test fuit vers le train.
  `pdbench` apprend ces statistiques sur le train seul (`preprocessing.py`). Le notebook de Thomas
  le corrige aussi avec son option `leak_free=True`, activée par défaut.
- Dans le notebook propre et dans les deux premières versions du brouillon,
  `class_weight="balanced"` est le réglage par défaut. Les probabilités sont alors faussées : Brier
  à 0,21, contre 0,12 dans la version Optuna qui l'enlève. `pdbench` ne repondère jamais les classes.
- Le découpage est aléatoire par défaut (`temporal=False`). `pdbench` découpe dans le temps les
  bases datées.
- La colonne `Unnamed: 0` (l'index du CSV) reste une variable du modèle : elle apparaît dans les
  importances du run XGBoost et du run TabPFN. `pdbench` la retire (`LC_USELESS`).
- `addr_state` (État de résidence) est utilisée comme variable. `pdbench` la retire par défaut, car
  c'est une variable sensible.
- La liste des fuites (`LEAKAGE_COLS`) est plus courte que celle de `pdbench` (`LC_LEAKAGE`). La
  plupart des colonnes manquantes (`hardship_*`, `settlement_*`) disparaissent quand même avec le
  filtre des 50 % de valeurs manquantes.

**TabPFN (Thomas)** :

- Le modèle ne voit que 10 000 lignes d'entraînement (le contexte). Pour comparer avec LightGBM, il
  faut le faire à taille de train égale.
- Dans le run enregistré, `issue_d` et `credit_history_years` sont supprimées comme « constantes ».
  Les dates de ce `Datos.csv` n'ont sans doute pas été lues au format `%b-%Y` : il n'y avait donc
  ni ancienneté de crédit ni découpage temporel possible. À vérifier avec Thomas.
- La première cellule attend une clé Prior Labs personnelle (`COLLER_VOTRE_TOKEN_ICI`). Ne jamais
  y coller sa clé dans une version commitée : utiliser les Secrets de Colab (voir
  [`data/README.md`](../../data/README.md)).

**Logit bayésienne (Martin)** :

- Le découpage est 70 % / 30 % avec une validation croisée à 5 blocs, alors que `pdbench` découpe
  64 / 16 / 20. Les AUC sont proches (0,784 ici, 0,785 annoncé en réunion) mais pas identiques.
- `statut_perso_sexe` est exclue, mais `travailleur_etranger` est gardée. `pdbench` retire les
  deux par défaut.
- Dans le test « peu de données », un avertissement signale un R-hat supérieur à 1,01 pour au moins
  un tirage : la convergence n'est pas garantie sur les plus petits échantillons.

## Ajouter un notebook ici

Voir [`CONTRIBUTING.md`](../../CONTRIBUTING.md#notebooks). En résumé : `prenom_sujet.ipynb`, aucune
donnée ni clé, et une ligne dans le tableau ci-dessus.
