"""Chargement unifié des datasets (matchups, profils, patch notes, historique)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def load_matchups(path: Path | None = None) -> dict[str, dict[str, dict[str, int]]]:
    target = path or (DATA_DIR / "matchups.json")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or (DATA_DIR / "champion_profiles.json")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_role_roster(path: Path | None = None) -> dict[str, Any]:
    """Charge le catalogue complet (~169 champions) classé par rôle (TOP, JUNGLE, MID, ADC, SUPPORT)."""
    target = path or (DATA_DIR / "champions_by_role.json")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_patch_notes(path: Path | None = None) -> str:
    target = path or (DATA_DIR / "sample_patch_notes.txt")
    return target.read_text(encoding="utf-8")


def load_match_history(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or (DATA_DIR / "sample_match_history.json")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_all_opponents(matchups: dict[str, dict[str, dict[str, int]]]) -> list[str]:
    opponents: set[str] = set()
    for data in matchups.values():
        opponents.update(data["matchups"].keys())
    return sorted(opponents)


def score_to_payoff(score: float) -> float:
    """Convertit un score [1, 5] en payoff centré [-1.0, +1.0] (3 -> 0.0)."""
    return (score - 3.0) / 2.0


def score_to_winrate(score: float) -> float:
    """Convertit un score [1, 5] en winrate estimé [0.42, 0.58] (3 -> 0.50)."""
    return 0.50 + 0.04 * (score - 3.0)
