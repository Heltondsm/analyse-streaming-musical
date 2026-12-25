# 🎵 Catalogue musical : analyse statistique et optimisation du calendrier de sortie

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-0467DF?style=flat-square&logo=meta&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-22c55e?style=flat-square)

114 000 morceaux Spotify et 9,8 millions de lignes de classements. J'ai décrit un catalogue musical avec de vrais tests statistiques, puis analysé la place de la Pop dans le Top 200 mondial. **Résultat : un calendrier de sortie concret, décembre plutôt que septembre et jamais le vendredi, et une prévision validée sur 90 jours avant d'être utilisée.**

---

## 📖 Contexte

MeloWave (cas fictif) est un distributeur musical indépendant. Il accompagne des labels et des artistes sur les plateformes de streaming. Deux questions m'ont été posées :

1. **Que contient vraiment le catalogue ?** Qualité des données, profil sonore des genres, et trois questions précises à trancher avec des tests, pas avec des graphiques.
2. **Peut-on anticiper la présence d'un genre dans les classements ?** Cas étudié : la Pop, sur le marché mondial, avec une prévision à 6 mois.

Le projet tient en deux notebooks, un par question.

---

## 🎯 Ce que j'ai fait

- Audit qualité et nettoyage d'un catalogue de 114 000 lignes, **en quantifiant chaque ligne retirée**
- Description du catalogue : distributions, asymétrie, valeurs aberrantes (IQR), classements d'artistes, profil sonore de 5 genres
- **Trois tests statistiques** choisis selon la nature des variables, conditions vérifiées avant chaque test, **taille d'effet** à chaque fois
- Construction d'une série quotidienne sur 1 405 jours, avec **diagnostic des jours à zéro**
- Prévision Prophet **validée sur 90 jours jamais vus** face à une méthode de référence, puis prévision finale à 6 mois

---

## 🔍 Résultats clés

### 1️⃣ 24 259 identifiants répétés, gardés après vérification

Le fichier compte 114 000 lignes mais seulement 89 741 `track_id` différents. Le réflexe serait un `drop_duplicates("track_id")`. Je ne l'ai pas fait : un morceau rangé dans plusieurs genres apparaît une fois par genre. Baby Blue de Badfinger revient 9 fois, seul le genre change.

Avant de trancher, j'ai vérifié sur tout le catalogue que les lignes d'un même morceau ne se contredisent jamais :

```python
# est-ce que les caracteristiques audio varient pour un meme morceau ?
variations = df.groupby("track_id")[audio + ["popularity"]].nunique().max()
print(variations)

# Résultat : 1 pour les 10 variables audio, 2 pour la popularité
# (720 morceaux seulement, 1,7 point d'écart en moyenne)
```

J'ai donc travaillé avec deux tables :
- `df_genre` (113 549 lignes) : un morceau dans un genre, pour comparer les genres
- `df_morceaux` (89 740 lignes) : un morceau une seule fois, pour les distributions et les classements

Au final je n'ai retiré que **451 lignes sur 114 000 (0,4 %)** : 450 doublons stricts et une ligne sans titre ni durée. Les 163 mesures impossibles (tempo ou signature rythmique à 0) sont marquées, pas supprimées.

### 2️⃣ Être présent et être écouté, ce sont deux classements différents

![Classements d'artistes](images/classements_artistes.png)

Aucun des 15 artistes les plus présents n'est dans les 15 plus écoutés. George Jones a 332 morceaux dans le catalogue, Frank Ocean en a 21 avec 75 de popularité moyenne. Pour le classement de droite, j'impose un minimum de 10 morceaux : sans ce seuil, un artiste avec un seul titre viral passerait premier.

Autre point : 9 347 morceaux ont une popularité nulle, et ils se concentrent sur quelques genres (68 % des morceaux de jazz sont à zéro). J'y vois plutôt un biais de collecte (rééditions, doublons d'enregistrement) qu'un public qui n'écoute pas de jazz. Je n'ai donc pas classé les genres du meilleur au pire.

### 3️⃣ Les tests statistiques : la taille d'effet avant la p-value

Shapiro-Wilk rejette la normalité sur toutes les variables (p ≤ 2,7e-20 sur un échantillon de 5 000 morceaux). Je suis donc parti sur les tests non paramétriques.

| Question | Test retenu | Pourquoi ce test | Taille d'effet |
|---|---|---|---|
| Les variables audio sont-elles liées ? | Spearman | deux variables quantitatives, normalité rejetée | ρ = 0,753 (energy et loudness) |
| La popularité change-t-elle selon le genre ? | Kruskal-Wallis | 114 groupes, variances inégales (Levene) | ε² = 0,272 |
| Le contenu explicite dépend-il du genre ? | khi carré | deux variables qualitatives, 0 case sous 5 attendus | V de Cramér = 0,402 |

Avec 113 549 lignes, les trois p-values tombent à zéro. Elles ne suffisent donc pas : **je lis la taille d'effet pour savoir si le lien compte vraiment**. Par exemple, environ 27 % de l'écart de popularité entre morceaux vient du genre.

```python
# taille d'effet : la part de l'ecart de popularite expliquee par le genre
H, p_kruskal = stats.kruskal(*groupes)
epsilon2 = (H - k + 1) / (n - k)

# Résultat : H = 30 955, epsilon2 = 0,272
```

### 4️⃣ Cinq jours à zéro, et aucun vrai zéro

Sur 1 405 jours, la Pop tombe à zéro 5 fois. J'ai regardé le classement complet de ces jours-là :

| Date | Lignes ce jour-là | Dont genre renseigné |
|---|---|---|
| 23/02/2017 | 0 | 0 |
| 30/05/2017 | 0 | 0 |
| 31/05/2017 | 0 | 0 |
| 02/06/2017 | 0 | 0 |
| 09/06/2018 | 200 | 0 |

Quatre jours sont des trous de collecte (aucun morceau ce jour-là). Le 09/06/2018, le classement est bien là, mais la colonne genre est vide pour les 200 morceaux. Je les ai passés en valeur manquante plutôt qu'en zéro, sinon le modèle aurait appris des chutes brutales qui n'ont jamais eu lieu.

### 5️⃣ Le vendredi est un point bas pour la Pop

![Rythmes de la série](images/rythmes_pop.png)

La Pop occupait 94,1 places sur 200 en moyenne en 2017, et 73,7 en 2020. Elle reste le premier genre du classement mais elle recule.

Le vendredi (79,9) et le samedi (79,6) sont les deux points bas de la semaine. Le vendredi, les nouveautés de tous les genres entrent dans le classement et poussent dehors des titres Pop déjà installés. Le hip hop le montre : sa part passe de 12,3 % du lundi au jeudi à 13,8 % le vendredi. Sur l'année, décembre est le point haut (86,7).

### 6️⃣ Une prévision validée avant d'être utilisée

J'ai mis de côté les 90 derniers jours (du 08/08 au 05/11/2020) sans y toucher, et choisi le réglage de Prophet (`changepoint_prior_scale`) sur un deuxième découpage, à l'intérieur de l'entraînement. Chaque méthode est jugée sur des jours qu'elle n'a jamais vus.

| Méthode | Erreur moyenne sur 90 jours (morceaux par jour) |
|---|---|
| Moyenne des 7 derniers jours | **4,99** |
| Prophet | 16,92 |

Chaque méthode a son usage, et la validation dit laquelle utiliser :
- **Pour suivre le niveau à court terme**, la moyenne des 7 derniers jours est la plus précise : c'est elle que je recommande.
- **Pour comprendre les rythmes**, Prophet isole la tendance qui baisse, le creux du vendredi et le pic de décembre. C'est sur eux que repose le calendrier de sortie.

---

## 💡 Conclusion

> **Pour sortir un titre Pop : viser décembre plutôt que septembre, et éviter le vendredi.**

- Décembre est le point haut de l'année (86,7 morceaux Pop par jour dans le Top 200), contre 76,9 en septembre.
- Le vendredi, les nouveautés de tous les genres entrent dans le classement et poussent dehors des titres Pop déjà installés.
- Pour suivre le niveau semaine après semaine, la moyenne des 7 derniers jours est l'indicateur le plus fiable.
- La prévision à 6 mois annonce 81,9 morceaux Pop par jour en moyenne.

---

## 🗂️ Les données

| Fichier | Contenu | Dans le repo |
|---|---|---|
| `spotify-tracks-dataset-detailed.csv` | 114 000 morceaux, 114 genres, 20 colonnes (variables audio, popularité, genre) | ✅ 19 Mo |
| `release_dates_genre_2017_2020.csv` | 51 753 sorties avec leur date et leur genre | ✅ 5,8 Mo |
| `chart_tracks_genre_2017_2020.csv` | Top 200 quotidien de 35 marchés, 2017-2020, 9,8 millions de lignes | ❌ 1,4 Go |

Le fichier des classements dépasse la limite de GitHub (100 Mo). Le notebook 2 est publié déjà exécuté, tous les résultats et graphiques sont visibles sans le relancer.

Le catalogue vient du [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) publié sur Kaggle par Maharshi Pandya (base sous licence ODbL), sans sa colonne d'index.

---

## 🛠️ Technologies utilisées

- **Python 3.12**
- **Pandas / NumPy** : nettoyage, agrégations, construction de la série quotidienne
- **SciPy** : Shapiro-Wilk, Levene, Spearman, Pearson, Kruskal-Wallis, ANOVA, khi carré
- **Prophet** : modélisation de la tendance et des rythmes hebdomadaire et annuel
- **Matplotlib / Seaborn** : graphiques
- **JupyterLab**

---

## 📂 Structure du projet

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_analyse_catalogue.ipynb   # audit, description, tests statistiques
│   └── 02_prevision_genre.ipynb     # série quotidienne, Prophet, prévision à 6 mois
├── data/
│   ├── spotify-tracks-dataset-detailed.csv
│   └── release_dates_genre_2017_2020.csv
└── images/                          # graphiques repris dans ce README
```

---

## 🚀 Installation et utilisation

```bash
git clone https://github.com/Heltondsm/analyse-streaming-musical.git
cd analyse-streaming-musical
pip install -r requirements.txt
cd notebooks
jupyter lab
```

Le notebook 1 se relance tel quel. Pour relancer le notebook 2, il faut placer le fichier des classements dans `data/` sous le nom `chart_tracks_genre_2017_2020.csv`.

Le notebook 2 est paramétré dans sa première cellule. Pour étudier le hip hop sur le marché français, il suffit de changer deux valeurs :

```python
GENRE = "pop"
MARCHE = "Global"
JOURS_TEST = 90        # les 90 derniers jours servent a verifier le modele
JOURS_PREVISION = 180  # 6 mois de prevision finale
```

---

## 📈 Compétences démontrées

### Statistiques
- ✅ Choix du test selon la nature des variables, conditions vérifiées avant (normalité, variances, effectifs attendus)
- ✅ Lecture des tailles d'effet (ρ, ε², η², V de Cramér) et pas seulement des p-values
- ✅ Distributions : asymétrie, aplatissement, valeurs aberrantes par IQR

### Séries temporelles
- ✅ Série construite sur une grille de dates complète, faux zéros diagnostiqués
- ✅ Découpage chronologique, réglage choisi sans regarder le test
- ✅ Validation sur 90 jours jamais vus, face à une méthode de référence, avant toute utilisation

### Données
- ✅ Doublons vérifiés avant d'être supprimés, chaque exclusion quantifiée
- ✅ Chargement d'un fichier de 1,4 Go en ne lisant que 3 colonnes (598 Mo en mémoire)
- ✅ Biais de collecte repérés et signalés au lieu d'être interprétés

---

## 📧 Contact

**Helton Dos Santos Moreira**
Data Analyst | 10 ans d'expérience business (retail et e-commerce)

- 📧 Email : heltonmail8@gmail.com
- 💼 LinkedIn : [in/helton-dsm-data](https://linkedin.com/in/helton-dsm-data)
- 🐙 GitHub : [Heltondsm](https://github.com/Heltondsm)
- 🌐 Portfolio : [heltondsm.github.io](https://heltondsm.github.io/)

---

## 🔗 Autres projets

- [Data Quality et risque de crédit : fiabiliser un référentiel clients sous Dataiku](https://github.com/Heltondsm/dataiku-data-quality-referentiel-tiers), 12 règles de qualité, SIRENE et BODACC, 4 tableaux de bord, 99 % de l'encours surveillable une fois les SIREN validés, contre 93,8 %
- [Détection de faux billets : 4 modèles comparés, une application livrée](https://github.com/Heltondsm/python-detection-faux-billets), qualité des données (37 valeurs manquantes estimées, valeurs extrêmes gardées), régression logistique à 98 faux sur 100 et aucun vrai billet bloqué
- [Pilotage financier d'une PME : trésorerie, impayés et comparaison au secteur](https://github.com/Heltondsm/pilotage-financier-pme), Airflow, dbt, BigQuery et Power BI, prévision de trésorerie à 4,8 % du réel à 30 jours, 43 contrôles dbt
- [CRM data et agents IA : centraliser opportunités, contacts et échanges](https://github.com/Heltondsm/crm-data-agents-ia), PostgreSQL alimenté par des API, collecte Python planifiée, opportunités notées par IA, testé automatiquement à chaque push
- [Étude de marché par clustering : choisir les pays où exporter de la volaille bio](https://github.com/Heltondsm/python-etude-marche-clustering-pays), ACP, CAH et k-means sur 170 pays, 4 familles, 3 marchés prioritaires
- [Pipeline dbt : profils sociodémographiques](https://github.com/Heltondsm/dbt-demographics-pipeline), Snowflake et DuckDB, 26 tests, reproductible en une commande
- [Pipeline de veille du marché de l'emploi](https://github.com/Heltondsm/job-market-pipeline), APIs France Travail et INSEE Sirene, 787 offres et 1 135 entreprises en 14 secondes
- [Prévision de ventes e-commerce : SARIMA](https://github.com/Heltondsm/ecommerce-sales-analysis-sarima), séries temporelles, 64 combinaisons testées, intervalles de confiance
- [Tableau de bord Power BI : portefeuille de projets](https://github.com/Heltondsm/powerbi-portefeuille-projets-rls), 104 projets dans 52 pays, sécurité au niveau des lignes sur 3 rôles, 25 mesures DAX
- [Tableau de bord Power BI : aide à la décision sur l'eau potable](https://github.com/Heltondsm/powerbi-aide-decision-eau-potable), 5 sources OMS et FAO, curseur de stabilité politique qui change la recommandation en direct

---

**Projet réalisé entre juillet et septembre 2026**
