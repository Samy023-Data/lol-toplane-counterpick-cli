#!/usr/bin/env python3
"""Outil CLI de recommandation de counter-picks Top Lane (League of Legends).

Interface légère 100% rétrocompatible avec la v1. Pour accéder aux 30 modules
avancés (Théorie des jeux, ALS, Graphes, Bayésien, Causal, NLP, SHAP, Dashboard),
utiliser `python3 lol_intel.py --help`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from lol_intel.nlp_explain import fuzzy_resolve_champion  # noqa: E402

DEFAULT_DATA = ROOT_DIR / "data" / "matchups.json"

SCORE_MESSAGES = {
    5: "Counter-pick dominant : gros avantage en lane.",
    4: "Très bon pick : avantage confortable dans le match-up.",
    3: "Match-up équilibré (50/50) : tout dépend de l'exécution.",
    2: "Match-up défavorable : demande de jouer prudemment.",
    1: "Match-up très difficile : à éviter si possible.",
}


def normalize_name(name: str) -> str:
    """Normalise un nom de champion (insensible à la casse, espaces et apostrophes)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_matchups(path: Path = DEFAULT_DATA) -> dict[str, dict[str, dict[str, int]]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_opponents(champions: dict) -> list[str]:
    opponents = set()
    for data in champions.values():
        opponents.update(data["matchups"].keys())
    return sorted(opponents)


def resolve_name(query: str, candidates: list[str], allow_fuzzy: bool = True) -> str | None:
    norm_q = normalize_name(query)
    if not norm_q:
        return None
    for cand in candidates:
        if normalize_name(cand) == norm_q:
            return cand
    prefix_matches = [c for c in candidates if normalize_name(c).startswith(norm_q)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if allow_fuzzy:
        res = fuzzy_resolve_champion(query, candidates, max_distance=2)
        if res["resolved"] and res["confidence"] >= 0.72:
            return res["resolved"]
    return None


def message_pour_score(score: int) -> str:
    return SCORE_MESSAGES.get(score, "Score de match-up non défini.")


def recommander_champions(
    matchup: str, champions: dict, top_n: int = 3
) -> tuple[str | None, list[tuple[str, int]]]:
    """Retourne le nom résolu de l'adversaire et le top N des champions recommandés."""
    resolved = resolve_name(matchup, list_opponents(champions))
    if resolved is None:
        return None, []
    recs = [
        (champ, data["matchups"][resolved])
        for champ, data in champions.items()
        if resolved in data["matchups"]
    ]
    recs.sort(key=lambda item: (-item[1], item[0]))
    return resolved, recs[:top_n]


def champion_summary(
    champion_query: str, champions: dict
) -> tuple[str | None, list[tuple[str, int]], list[tuple[str, int]]]:
    resolved = resolve_name(champion_query, list(champions.keys()))
    if resolved is None:
        return None, [], []
    items = sorted(champions[resolved]["matchups"].items(), key=lambda x: (-x[1], x[0]))
    best = [x for x in items if x[1] >= 4]
    worst = sorted([x for x in items if x[1] <= 2], key=lambda x: (x[1], x[0]))
    return resolved, best, worst


def interactive_loop(champions: dict, top_n: int) -> None:
    print("=== Recommandateur de Counter-Picks Top Lane ===")
    print("Tape le nom d'un champion adverse (ex. 'mordkaiser', 'list' ou 'q').\n")
    while True:
        try:
            query = input("Champion adverse > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nÀ bientôt sur la Faille !")
            break
        if not query or query.lower() in {"q", "quit", "exit"}:
            break
        if query.lower() == "list":
            print("Adversaires connus :", ", ".join(list_opponents(champions)))
            print()
            continue
        resolved, recs = recommander_champions(query, champions, top_n=top_n)
        if not resolved:
            print(f"Champion '{query}' introuvable. Tape 'list' pour afficher la liste.\n")
            continue
        print(f"\nTop {len(recs)} picks contre {resolved} :")
        for champ, score in recs:
            print(f"  - {champ:<12} (Score {score}/5) : {message_pour_score(score)}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommande les meilleurs champions Top Lane contre un adversaire donné."
    )
    parser.add_argument("opponent", nargs="?", help="Nom du champion adverse (ex. Tryndamere, Cho'Gath).")
    parser.add_argument("--top", type=int, default=3, help="Nombre de recommandations (défaut : 3).")
    parser.add_argument("--list", action="store_true", help="Afficher tous les adversaires disponibles.")
    parser.add_argument("--pool", action="store_true", help="Afficher les champions du pool.")
    parser.add_argument("--champion", type=str, help="Afficher le profil d'un champion du pool.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Chemin vers matchups.json.")
    args = parser.parse_args()

    champions = load_matchups(args.data)

    if args.pool:
        print("Champions du pool :", ", ".join(sorted(champions.keys())))
        return
    if args.list:
        print("Adversaires connus :", ", ".join(list_opponents(champions)))
        return
    if args.champion:
        resolved, best, worst = champion_summary(args.champion, champions)
        if not resolved:
            print(f"Champion '{args.champion}' absent du pool.")
            return
        print(f"=== Profil de {resolved} ===")
        print("Meilleurs match-ups (4-5/5) :", ", ".join(f"{c} ({s})" for c, s in best) or "Aucun")
        print("Match-ups difficiles (1-2/5) :", ", ".join(f"{c} ({s})" for c, s in worst) or "Aucun")
        return
    if args.opponent:
        resolved, recs = recommander_champions(args.opponent, champions, top_n=args.top)
        if not resolved:
            print(f"Champion adverse '{args.opponent}' introuvable. Utilise --list.")
            return
        print(f"Top {len(recs)} recommandations contre {resolved} :")
        for champ, score in recs:
            print(f"  - {champ:<12} (Score {score}/5) : {message_pour_score(score)}")
        return

    interactive_loop(champions, top_n=args.top)


if __name__ == "__main__":
    main()
