# Point d'équipe — où on en est et ce qu'on fait ensuite

*Mis à jour le 1er décembre 2026. À lire par toute l'équipe (10 minutes).*

## En une minute

- **Le sujet** : montrer si des méthodes de machine learning prédisent mieux la probabilité de
  défaut (PD) que la régression logistique, sans perdre ce que le régulateur exige
  (explicabilité, stabilité, probabilités fiables).
- **Ce qui est décidé** : 4 modèles (logit, arbres boostés, logit bayésienne, TabPFN), 5 axes de
  mesure, 6 jeux de données (4 particuliers, 2 entreprises), Lending Club comme base de travail.
- **Ce qui est fait** : état de l'art, exploration des datasets, une baseline logit sur 5 d'entre
  eux, un premier LightGBM sur Lending Club, un premier TabPFN (Thomas) et une logit bayésienne
  sur German (Martin).
- **Le problème** : chacun a mesuré à sa façon (découpage, seuil, métriques), donc les chiffres
  ne se comparent pas encore.
- **La solution** : ce repo. Une commande lance n'importe quel modèle sur n'importe quel dataset
  avec exactement le même protocole. À partir de maintenant, **on ne publie plus un chiffre qui ne
  sort pas de `pdbench`**.

---

## 1. Le sujet en clair

**La PD**, c'est la probabilité qu'un emprunteur ne rembourse pas, en général sur un horizon d'un
an. Une banque s'en sert pour accepter ou refuser un crédit, fixer un taux, provisionner les pertes
(IFRS 9) et calculer ses fonds propres (modèles internes « IRB »).

**Pourquoi la logistique domine** : elle est simple, chaque coefficient se lit (« +1 point de
taux d'endettement = +x % de risque »), et le régulateur la connaît par cœur.

**Pourquoi tester autre chose** : les relations réelles ne sont pas toujours linéaires
(un jeune *et* très endetté est bien plus risqué que la somme des deux effets), et les
superviseurs (BCE, EBA) acceptent désormais le machine learning **sous conditions** :
transparence, gouvernance, explicabilité.

**Ce qu'EY attend** (fiche projet) : un état de l'art, au moins deux approches implémentées, un
benchmark sur base commune, des analyses d'explicabilité, et une recommandation
**« quelle méthode pour quel contexte »** (beaucoup ou peu de données, besoin d'interprétabilité,
information de structure disponible).

## 2. L'état de l'art à retenir

| Famille | L'idée en une phrase | Force | Faiblesse | Quand l'utiliser | Statut |
|---|---|---|---|---|---|
| **Régression logistique** | Une somme pondérée des variables, passée dans une courbe en S pour donner une probabilité | Lisible, stable, acceptée par le régulateur | Ne voit pas les effets non linéaires ni les interactions sans travail manuel (découpage en classes, WoE) | Toujours : c'est la **référence** | Retenu |
| **Arbres boostés** (XGBoost, LightGBM) | Des centaines de petits arbres de décision, chacun corrigeant les erreurs des précédents | Souvent le meilleur sur données tabulaires ; gère valeurs manquantes, non-linéarités, interactions | Moins lisible : il faut SHAP pour expliquer ; peut sur-apprendre | Beaucoup de données, relations complexes | Retenu |
| **Logistique bayésienne** | La même logistique, mais chaque coefficient est une distribution plutôt qu'un chiffre | Donne une **fourchette** sur chaque PD ; partage l'information entre petits groupes (motifs, secteurs) | Lente (échantillonnage MCMC) ; pas plus performante que la logit | Peu de données, petits segments, besoin de mesurer l'incertitude | Retenu |
| **TabPFN** | Un transformer pré-entraîné sur des millions de jeux de données simulés, qui « lit » le nôtre et prédit sans entraînement | Très bon sur petits jeux, aucun réglage | Limité en taille de données (quelques milliers à dizaines de milliers de lignes selon la version), boîte noire, GPU conseillé | Petites bases (German, Taiwan, HMEQ) | Retenu (piste de recherche) |
| Deep learning tabulaire (FT-Transformer, SAINT…) | Réseaux de neurones adaptés aux tableaux | Interactions complexes | Lourd, rarement meilleur que les arbres sur ce type de données | — | Écarté (couvert par TabPFN) |
| Graphes (GNN) | Le risque d'un emprunteur dépend de ceux auxquels il est lié | Capte la contagion (fournisseurs, groupes) | Il faut un graphe de liens réels, qu'aucun de nos datasets n'a | Si des données de relations arrivent | Option |
| PRAGMA (Revolut) | Modèle de fondation sur l'historique de transactions | Très riche | Nécessite des données transactionnelles qu'on n'a pas | — | Écarté |

**Le message clé pour la soutenance** : la question n'est pas « quel modèle gagne », mais
« quel gain de performance vaut quelle perte de lisibilité, dans quel contexte ».

## 3. Les métriques, expliquées simplement

Les 5 axes décidés au Meeting_1, tous calculés automatiquement par le repo :

| Axe | Question | Métriques | Comment lire |
|---|---|---|---|
| Discrimination | Le modèle classe-t-il les mauvais payeurs au-dessus des bons ? | **AUC**, **Gini** (= 2×AUC − 1, l'unité des banques), **KS** | AUC 0,5 = hasard, 0,7 = correct en crédit conso, 0,8+ = bon |
| Calibration | Une PD de 5 % donne-t-elle bien 5 % de défauts ? | **Brier**, **ECE**, pente de calibration, diagramme de fiabilité | Brier et ECE : plus bas = mieux ; pente idéale = 1 |
| Robustesse | Le modèle tient-il dans le temps ? | AUC par année du test, **PSI** | PSI < 0,1 stable, > 0,25 dérive |
| Explicabilité | Peut-on justifier chaque PD ? | Coefficients (logit), **SHAP** (arbres) | Les variables clés doivent avoir un sens métier |
| Incertitude | La PD est-elle sûre ? | Largeur des intervalles (bayésien) | Plus large = moins de confiance |

À côté, les métriques « métier » (précision, rappel, F2) dépendent d'un **seuil** de décision.
Dans le repo, ce seuil est toujours choisi sur la validation, puis appliqué au test.
**Ne jamais comparer deux modèles sur un rappel obtenu avec des seuils différents.**

## 4. Ce qui a été fait

| Quand | Quoi |
|---|---|
| Oct. | Lancement avec EY, état de l'art par famille (Julien arbres, Antonin deep learning, Thomas TabPFN, Martin bayésien, Victorien graphes, Zohra benchmark) |
| ~23 oct. — Meeting_1 | Revue de 7 familles, choix de 4 modèles, protocole en 5 axes |
| ~13 nov. — Meeting_2 | Choix des datasets, baseline logit sur chacun |
| Fin nov. — Meeting_3 | Premiers résultats LightGBM sur Lending Club ; prochaine étape annoncée : une pipeline standardisée |
| 30 nov. | Ce repo : la pipeline standardisée |
| 1er déc. | Téléchargement automatique testé pour de vrai sur 5 bases (Home Credit reste à tester avec un compte Kaggle) ; notebooks de Victorien, Thomas et Martin rangés dans [`notebooks/equipe/`](../notebooks/equipe/README.md) |

**Les notebooks de l'équipe** (chiffres lus dans les notebooks, chacun avec son propre protocole,
donc **pas comparables entre eux**) :

- **TabPFN (Thomas)** : un premier TabPFN tourne sur un extrait de Lending Club (227 214 prêts), sur
  GPU Colab. Le modèle ne lit que 10 000 lignes d'entraînement (7 % du train), et obtient une AUC de
  0,714 sur le test (Brier 0,138). C'est du même ordre que les arbres sur Lending Club, avec 14 fois
  moins de lignes. Le notebook calcule aussi des importances (SHAP approché et permutation) : le taux
  d'intérêt et le revenu arrivent en tête, comme pour LightGBM.
- **LightGBM / XGBoost (Victorien)** : LightGBM réglé par Optuna, AUC 0,707 [0,700 ; 0,715] contre
  0,700 pour une logit sur le même test.
- **Logit bayésienne (Martin)** : sur German, AUC 0,784 contre 0,782 pour la logit classique. Le
  gain apparaît surtout avec peu de données : avec 100 prêts, le Brier passe de 0,295 à 0,206.

**Les datasets**

| Dataset | Segment | Taille | Daté ? | Rôle |
|---|---|---|---|---|
| Lending Club 2007-2020 | Particuliers (USA) | ~1,8 M prêts terminés | Oui | Base de travail |
| Home Credit | Particuliers | 307 k | Non | Test |
| German Credit | Particuliers | 1 000 | Non | Peu de données |
| HMEQ | Particuliers (hypothécaire) | 6 000 | Non | Test |
| SBA | PME (USA) | ~900 k | Oui | Test entreprises, daté |
| Taiwan Bankruptcy | Entreprises cotées | 6 800 | Non | Test entreprises, ratios financiers |

**Les premiers résultats** (meilleure logit par dataset, chiffres des slides, **pas encore
comparables entre eux**) : Taiwan 0,90 d'AUC, SBA 0,85, German 0,79, Home Credit 0,75,
Lending Club 0,70. Le LightGBM fait 0,70 sur Lending Club : pas mieux que la logit pour l'instant.

## 5. Ce qu'il faut savoir (les pièges)

1. **Fuite d'information** : une variable connue *après* l'octroi (montant remboursé, recouvrements,
   date du dernier paiement…) fait exploser l'AUC artificiellement. La liste est dans
   `src/pdbench/data/loaders.py`.
2. **Tout s'apprend sur le train** : médianes, normalisation, bornes des valeurs extrêmes.
   Les calculer sur toute la base laisse fuir le test. Le repo le fait correctement.
3. **Le découpage dans le temps** : sur Lending Club et SBA, on entraîne sur le passé et on teste
   sur les prêts les plus récents. C'est plus dur, mais c'est la vraie question du régulateur.
4. **Pas de repondération des classes** (`class_weight="balanced"`) : ça améliore le rappel
   mais fausse les probabilités. Or une PD doit être une vraie probabilité.
5. **Variables sensibles** (sexe, situation familiale, nationalité, lieu de résidence) : retirées
   par défaut. Un modèle de crédit ne peut pas les utiliser.
6. **Un écart d'AUC de 0,005 ne veut rien dire** si les intervalles de confiance se chevauchent :
   le repo donne l'intervalle à chaque run.

## 6. Le repo en 5 minutes

```bash
git clone https://github.com/pavass06/credit-risk-pd-ml.git && cd credit-risk-pd-ml
pip install -e ".[trees]"
pdbench run -d synthetic -m logit_l2 lgbm      # test d'installation, sans données
pdbench run -d german -m logit logit_l2 lgbm xgb
pdbench benchmark                               # tableau dans results/benchmark.md
```

- Les données ne vont **jamais** dans le repo (il est public), mais elles se téléchargent toutes
  seules au premier usage depuis l'UCI ou Kaggle : `pdbench run -d taiwan -m logit_l2` suffit.
  Pour TabPFN, chacun crée sa propre clé Prior Labs. Détails dans `data/README.md`.
- Sur Colab : `notebooks/00_quickstart_colab.ipynb`.
- On ne pousse jamais sur `main` : une branche, une Pull Request, une relecture (voir
  `CONTRIBUTING.md`).
- Ajouter un modèle = une classe de ~20 lignes ; il est automatiquement évalué comme les autres.

## 7. Next steps (proposition, à valider ensemble)

**Cette semaine, tout le monde** : installer le repo, lancer le test d'installation, envoyer son
pseudo GitHub à Julien pour l'invitation.

| Qui | Quoi | Sur quelles bases |
|---|---|---|
| Julien | Benchmark logit vs LightGBM vs XGBoost avec le protocole commun ; vérifier les résultats du projet historique ; analyse SHAP et lecture réglementaire des arbres | Lending Club, puis SBA |
| Victorien | Vérifier que le chargeur Lending Club donne les mêmes lignes que son nettoyage ; porter ses réglages Optuna dans `trees.py` | Lending Club |
| Thomas | Faire tourner TabPFN sur GPU (Colab) ; comparer avec LightGBM à taille de train égale | German, Taiwan, HMEQ, puis Lending Club sous-échantillonné (1 000 / 5 000 / 10 000 lignes) |
| Martin | Retrouver son AUC German (0,785) avec `bayes_logit` ; l'étendre avec le secteur comme groupe | German, puis SBA |
| Antonin | Vérifier que `pdbench download -d all` récupère bien chaque base ; Home Credit avec les tables bureau | Tous |
| Zohra | Tenir le tableau de benchmark ; rédiger la grille « quelle méthode pour quel contexte » | Tous |

**Où lancer quoi** (pour XGBoost et TabPFN notamment) :

- **XGBoost / LightGBM** : sur toutes les bases, avec la priorité aux deux grandes bases datées,
  Lending Club et SBA : c'est là que les arbres ont assez de données pour montrer un gain, et
  qu'on peut tester la robustesse dans le temps.
- **TabPFN** : sur les petites bases (German, Taiwan, HMEQ), où il est le plus fort. Sur les
  grandes bases, le comparer aux autres modèles **à taille d'entraînement égale** : c'est ce qui
  répond à la question d'EY « données abondantes ou rares ».
- **Logit bayésienne** : German (peu de données) et SBA (secteurs comme groupes).

**Pour le prochain rendez-vous EY**, on présente :

1. Un tableau par dataset : AUC [intervalle], Gini, KS, Brier, ECE, PSI, pour chaque modèle.
2. Une carte de chaleur modèles × datasets (Gini) : qui gagne où.
3. Une courbe « performance selon la taille du train » : logit, bayésien, TabPFN, LightGBM.
4. Les diagrammes de fiabilité (`pdbench plot`) : qui donne des probabilités justes.
5. Les 10 variables qui comptent le plus, par modèle : est-ce que les arbres racontent la même
   histoire que la logit ?
6. Une première grille de recommandation par contexte.

## 8. Glossaire

- **PD** : probabilité de défaut.
- **AUC** : probabilité que le modèle donne une PD plus haute à un mauvais payeur tiré au hasard qu'à un bon.
- **Gini** : 2 × AUC − 1, la même information à l'échelle utilisée par les banques.
- **KS** : écart maximal entre la distribution des scores des bons et des mauvais payeurs.
- **Brier** : erreur quadratique moyenne entre la PD et ce qui s'est passé (0 ou 1).
- **Calibration** : accord entre PD prédites et taux de défaut observés.
- **PSI** : mesure de dérive de la population entre deux périodes.
- **SHAP** : décomposition d'une prédiction en contributions de chaque variable.
- **Out-of-time** : test sur une période postérieure à l'entraînement.
- **Fuite (leakage)** : utiliser une information qui ne serait pas disponible au moment de la décision.
- **IRB** : modèles internes des banques pour calculer leurs fonds propres, validés par le superviseur.
