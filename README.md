# LoL Top Lane Draft Intelligence & Counter-Pick Suite

[![CI](https://img.shields.io/badge/tests-36%20unit%20tests-brightgreen)](#tests--ci)
[![Python](https://img.shields.io/badge/python-3.10%2B%20stdlib%20pure-blue)](#architecture)
[![Features](https://img.shields.io/badge/data%20%26%20ML-30%20modules-purple)](#les-30-briques-techniques-implémentées)

Projet personnel **Data Science, Machine Learning, Théorie des Jeux & Software Engineering** appliqué à la phase de *Draft* Top Lane sur **League of Legends**.

Né comme un simple script CLI de counter-picks, le dépôt a été étendu en une **suite analytique complète de 30 briques techniques**, entièrement implémentées en **Python 3 pur (zéro dépendance externe pour le cœur algorithmique)**, reproductibles et couvertes par **36 tests unitaires** + CI GitHub Actions.

---

## Les 30 briques techniques implémentées

### Pilier 1 — Théorie des Jeux & Optimisation Combinatoire (`src/lol_intel/game_theory.py`)
1. **Équilibre de Nash en stratégies mixtes** (*Zero-Sum Fictitious Play*) sur la matrice anti-symétrique des duels du pool.
2. **Optimiseur de Blind Pick** selon 4 critères de décision : **Wald (Maximin)**, **Hurwicz**, **Regret de Savage** et espérance pondérée par le pick-rate.
3. **Optimisation de Champion Pool minimal** (*Weighted Maximum Set Cover* combinatoire exact pour un pool de taille $k$).
4. **Recommandateur de Ban optimal** par **Expected Utility Gain contrefactuel** (gain net d'espérance de winrate).
5. **Solveur de Draft Blue vs Red** par arbre **Minimax avec élagage Alpha-Beta** (Bans + Blind Pick + Counter-Pick).

### Pilier 2 — Systèmes de Recommandation & Apprentissage de Préférences (`src/lol_intel/recommender.py`)
6. **Factorisation de Matrice (ALS/SGD régularisé L2)** : imputation des match-ups manquants de `matchups.json` et extraction de facteurs latents.
7. **Filtrage Collaboratif Champion-Champion** (corrélation de Pearson & similarité Cosinus) pour détecter les *champions jumeaux* et les *partenaires complémentaires*.
8. **Content-Based Filtering (TF-IDF + vecteur d'attributs)** & **Cold Start** pour estimer les match-ups d'un champion absent du pool.
9. **Bandits Manchots Contextuels** (**Thompson Sampling Beta-Bernoulli** & **UCB1**) équilibrant exploration de nouveaux counters et exploitation des mains.
10. **Ratings Bradley-Terry (MLE MM)** & **Glicko-2 bayésien** (Rating $R$ + incertitude $RD$).

### Pilier 3 — Graphes & Analyse de Réseaux de Match-ups (`src/lol_intel/graph_analytics.py`)
11. **Graphe orienté pondéré des counters** (`Counter Network`) avec export natif **Graphviz DOT** et **GraphML** (Gephi / Cytoscape).
12. **PageRank & Eigenvector Centrality** (*Meta Dominance Score* pondérant la qualité des adversaires battus).
13. **Détection de cycles Pierre-Feuille-Ciseaux** (triangles intransitifs $A \succ B \succ C \succ A$).
14. **Détection de communautés de méta** (*Label Propagation* + **Modularité $Q$ de Newman-Girvan**).
15. **Chaîne de Counter optimale (Dijkstra)** & **Betweenness Centrality (algorithme de Brandes)** pour repérer les champions pivots.

### Pilier 4 — Inférence Bayésienne, Monte Carlo & Analyse Causale (`src/lol_intel/statistics_causal.py`)
16. **Estimation Bayésienne de Winrate** (*Empirical Bayes Beta-Binomial Shrinkage* + intervalles de crédibilité à 95 %).
17. **Simulateur Monte Carlo de Saison Ranked** (trajectoires LP/MMR, quantiles P10/P50/P90, drawdown moyen, probabilité de rang cible).
18. **Tests A/B Séquentiels** (**Wald SPRT** + **Bayes Factor $BF_{10}$**) pour valider un build ou un pick sans biais de *peeking*.
19. **Inférence Causale sur le Draft** (*Propensity Score Stratification* & **ATE**) pour isoler l'effet causal réel du counter-pick du biais de maîtrise.
20. **Détection de Tilt & Hot-Hand** (**Chaîne de Markov** ordre 1/2 + **Test de Runs de Wald-Wolfowitz**).

### Pilier 5 — NLP, Explainability & Feature Engineering Gaming (`src/lol_intel/nlp_explain.py`)
21. **Recherche floue tolérante aux fautes** (**Distance de Levenshtein** + Jaccard sur bigrammes de caractères : `mordkaiser`, `tham kench`, `cho gath`).
22. **Analyseur NLP de Patch Notes** : extraction lexicale et numérique des Buffs/Nerfs (avec inversion sémantique sur les cooldowns/coûts) et projection d'impact.
23. **Synergie & Composition d'Équipe 5v5** : **Entropie de Shannon** sur les dégâts AD/AP/True + scoring Frontline/Engage et alerte *Full AD*.
24. **Explication additive type SHAP linéaire** : décomposition exacte de chaque score recommandé (`Lane + Maîtrise + Synergie 5v5 + Patch NLP + Méta`).
25. **Générateur de Scouting Report & Coaching NLG** (plan de jeu Early/Mid/Late, power spikes, itemisation anti-adversaire).

### Pilier 6 — Data Engineering Gaming, REST API & Dashboard (`engineering.py`, `api_server.py`, `dashboard_builder.py`)
26. **Connecteur Riot Games API / Data Dragon** avec **Token-Bucket Rate Limiter**, cache disque JSON et fallback offline.
27. **Base analytique SQLite (`MatchHistoryStore`)** pour enregistrer ses parties personnelles et recalculer les KPIs en SQL.
28. **Tracking de Drift de Méta inter-patchs** (**Divergence de Jensen-Shannon** + **Population Stability Index PSI**) avec alertes sur le pool.
29. **API REST JSON native + Spécification OpenAPI 3.0** (`/health`, `/recommend`, `/draft`, `/simulate`, `/scouting`, `/drift`, `/openapi.json`).
30. **Dashboard Interactif Standalone HTML/JS/SVG** (`reports/lol_draft_dashboard.html`) regroupant les 6 onglets interactifs sans serveur requis.

---

## Architecture

```text
lol-toplane-counterpick-cli/
├── counterpick.py                     # CLI rapide v1 (100% rétrocompatible + fuzzy search)
├── lol_intel.py                       # Master CLI exposant les 30 modules & --demo-all
├── data/
│   ├── matchups.json                  # Matrice originale des match-ups (8 pool × 40 adversaires)
│   ├── champion_profiles.json         # Attributs riches des 40 Top Laners (dégâts, stats, patchs)
│   ├── sample_patch_notes.txt         # Extrait de notes de patch pour le parseur NLP
│   └── sample_match_history.json      # Historique Ranked déterministe (120 parties)
├── src/lol_intel/
│   ├── data_loader.py                 # Chargement des datasets
│   ├── game_theory.py                 # Features #1 à #5
│   ├── recommender.py                 # Features #6 à #10
│   ├── graph_analytics.py             # Features #11 à #15
│   ├── statistics_causal.py           # Features #16 à #20
│   ├── nlp_explain.py                 # Features #21 à #25
│   ├── engineering.py                 # Features #26 à #28
│   ├── api_server.py                  # Feature #29
│   └── dashboard_builder.py           # Feature #30
├── reports/
│   └── lol_draft_dashboard.html       # Dashboard interactif autonome généré
├── tests/
│   ├── test_counterpick.py            # 6 tests de rétrocompatibilité CLI
│   └── test_lol_intel.py              # 30 tests unitaires (1 par brique)
└── .github/workflows/ci.yml           # Pipeline GitHub Actions
```

---

## Démarrage rapide

```bash
# 1. Exécuter la démonstration complète des 30 briques + générer le dashboard HTML
python3 lol_intel.py --demo-all

# 2. Recommandation explicable (SHAP + Fuzzy + Synergie 5v5) contre un adversaire
python3 lol_intel.py recommend mordkaiser --allies "Lee Sin,Yasuo,Jinx,Lulu"

# 3. Explorer un pilier précis (gametheory | recsys | graph | stats | patch)
python3 lol_intel.py gametheory
python3 lol_intel.py graph
python3 lol_intel.py stats

# 4. Lancer l'API REST locale (http://127.0.0.1:8080/openapi.json)
python3 lol_intel.py serve --port 8080

# 5. Utiliser la CLI rapide originale
python3 counterpick.py "Cho'Gath" --top 5
```

---

## Tests & CI

```bash
python3 -m unittest discover -s tests -v
```

Toutes les vérifications (36 tests unitaires + exécution `--demo-all` + génération du dashboard) sont lancées automatiquement à chaque push via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
