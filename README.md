# LoL Top Lane Counter-Pick CLI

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
