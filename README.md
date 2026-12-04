# LoL Top Lane Counter-Pick CLI

<!-- PORTFOLIO-HIGHLIGHTS:START -->
![Python](https://img.shields.io/badge/Python-3.10+%20(Zero%20Deps)-3776AB?logo=python&logoColor=white) ![CLI](https://img.shields.io/badge/CLI-Interactive%20%26%20Tested-10B981)

## Chiffres clés (Matrice de match-ups Top Lane)

| Indicateur | Valeur |
|---|---|
| **Taille de la matrice** | **8 champions joués × 40 adversaires** = **320 scores de match-up** (échelle 1 à 5) |
| **Champion le plus polyvalent du pool** | **Olaf** avec une moyenne de **4,16 / 5** sur l'ensemble des 40 match-ups |
| **Dépendances externes** | **0** (bibliothèque standard Python uniquement + suite de tests unitaires) |

## Aperçu visuel (Heatmap des match-ups & Score moyen)

![Heatmap des match-ups Top Lane et scores moyens par champion](images/matchup_heatmap.png)
<!-- PORTFOLIO-HIGHLIGHTS:END -->


Petit outil personnel en ligne de commande (Python 3 pur, **sans aucune dépendance externe**) permettant d'identifier rapidement les meilleurs champions de son *champion pool* Top Lane face à un match-up adverse sur **League of Legends**.

## Fonctionnalités

- **Recommandation de counter-picks** classés par score de match-up (de `1/5` très défavorable à `5/5` counter-pick dominant).
- **Recherche tolérante** à la casse, aux espaces et à la ponctuation (ex. `cho'gath`, `k'sante`, `dr mundo`).
- **Mode interactif** ou **appel direct en CLI** (`--top`, `--list`, `--pool`, `--champion`).
- **Données séparées du code** dans `data/matchups.json` (8 champions joués × 40 adversaires Top Lane) pour faciliter les mises à jour de patch.

## Structure du dépôt

```text
lol-toplane-counterpick-cli/
├── counterpick.py            # Programme principal (CLI & mode interactif)
├── data/
│   └── matchups.json         # Matrice des scores de match-ups (1 à 5)
├── tests/
│   └── test_counterpick.py   # Tests unitaires (unittest)
├── .gitignore
└── README.md
```

## Utilisation

```bash
# Recommander les 3 meilleurs picks contre Tryndamere
python3 counterpick.py Tryndamere

# Afficher le top 5 contre Cho'Gath
python3 counterpick.py "Cho'Gath" --top 5

# Consulter les meilleurs et pires match-ups d'un champion du pool
python3 counterpick.py --champion Garen

# Lister les champions du pool ou les adversaires disponibles
python3 counterpick.py --pool
python3 counterpick.py --list

# Lancer le mode interactif
python3 counterpick.py
```

## Lancer les tests unitaires

```bash
python3 -m unittest discover -s tests -v
```
