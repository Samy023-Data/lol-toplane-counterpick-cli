"""Pilier 5 — NLP, Explainability & Feature Engineering Gaming (Features #21 à #25).

21. Recherche floue & correction de fautes (Distance de Levenshtein + N-grammes Jaccard).
22. Analyseur NLP de Patch Notes (Diff Buff/Nerf automatique & projection de scores).
23. Synergie & Composition 5v5 (Entropie de Shannon AD/AP/True + Frontline/Engage/Scaling).
24. Explication additive de la recommandation (Contributions exactes type SHAP linéaire).
25. Générateur de Scouting Report & Coaching NLG basé sur les données.
"""

from __future__ import annotations

import math
import re
from typing import Any


# ---------------------------------------------------------------------------
# Feature #21 : Recherche floue (Levenshtein + Character N-Gram Jaccard)
# ---------------------------------------------------------------------------
def _clean(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def levenshtein_distance(s1: str, s2: str) -> int:
    """Distance d'édition de Levenshtein exacte par programmation dynamique."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _char_ngrams(text: str, n: int = 2) -> set[str]:
    padded = f"^{text}$"
    return {padded[i : i + n] for i in range(max(1, len(padded) - n + 1))}


def fuzzy_resolve_champion(
    query: str,
    candidates: list[str],
    max_distance: int = 3,
) -> dict[str, Any]:
    """Résout un nom de champion même avec fautes de frappe (ex. 'mordkaiser', 'tham kench')."""
    q = _clean(query)
    if not q:
        return {"query": query, "resolved": None, "confidence": 0.0, "suggestions": []}

    scored: list[tuple[float, int, str]] = []
    q_ngrams = _char_ngrams(q, 2)

    for cand in candidates:
        c = _clean(cand)
        if c == q:
            return {"query": query, "resolved": cand, "confidence": 1.0, "suggestions": [cand]}
        dist = levenshtein_distance(q, c)
        c_ngrams = _char_ngrams(c, 2)
        jaccard = len(q_ngrams & c_ngrams) / max(1, len(q_ngrams | c_ngrams))
        prefix_bonus = 0.25 if c.startswith(q) else 0.0
        lev_sim = 1.0 - dist / max(len(q), len(c), 1)
        conf = min(0.99, 0.55 * lev_sim + 0.45 * jaccard + prefix_bonus)
        scored.append((conf, dist, cand))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    best_conf, best_dist, best_name = scored[0]
    accepted = best_name if (best_dist <= max_distance or best_conf >= 0.62) else None
    return {
        "query": query,
        "resolved": accepted,
        "confidence": round(best_conf, 3),
        "edit_distance": best_dist,
        "suggestions": [name for _, _, name in scored[:3]],
    }


# ---------------------------------------------------------------------------
# Feature #22 : Analyseur NLP de Patch Notes (Buff/Nerf & Impact Score)
# ---------------------------------------------------------------------------
POSITIVE_LEXICON = {"increased", "buffed", "higher", "bonus", "more", "stronger"}
NEGATIVE_LEXICON = {"reduced", "nerfed", "lower", "decreased", "less", "weaker"}
INVERTED_METRICS = {"cooldown", "mana", "cost", "cast time", "delay"}


def parse_patch_notes_nlp(patch_text: str) -> dict[str, Any]:
    """Parse les patch notes par champion et estime un score Buff/Nerf quantitatif [-1.0, +1.0].

    Gère l'inversion sémantique : 'cooldown reduced from 24s to 22s' est détecté comme un BUFF,
    tandis que 'cooldown increased from 15s to 17s' est détecté comme un NERF.
    """
    current_champ: str | None = None
    impacts: dict[str, dict[str, Any]] = {}
    num_transition = re.compile(r"from\s+(\d+(?:\.\d+)?)\s*(?:%|s)?\s+to\s+(\d+(?:\.\d+)?)", re.I)

    for raw_line in patch_text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current_champ = line[3:].strip()
            impacts[current_champ] = {"score": 0.0, "changes": [], "verdict": "NEUTRAL"}
            continue
        if not current_champ or not line.startswith("- "):
            continue

        lower = line.lower()
        is_inverted = any(tok in lower for tok in INVERTED_METRICS)
        delta_score = 0.0

        m = num_transition.search(lower)
        if m:
            old_v, new_v = float(m.group(1)), float(m.group(2))
            rel_change = (new_v - old_v) / max(abs(old_v), 1e-6)
            signed_change = -rel_change if is_inverted else rel_change
            delta_score = max(-0.5, min(0.5, signed_change * 2.0))
        else:
            pos_hits = sum(1 for w in POSITIVE_LEXICON if w in lower)
            neg_hits = sum(1 for w in NEGATIVE_LEXICON if w in lower)
            raw_dir = pos_hits - neg_hits
            if is_inverted:
                raw_dir = -raw_dir
            delta_score = 0.25 * raw_dir

        impacts[current_champ]["score"] += delta_score
        impacts[current_champ]["changes"].append(
            {
                "text": line[2:],
                "delta": round(delta_score, 3),
                "direction": "BUFF" if delta_score > 0.02 else ("NERF" if delta_score < -0.02 else "ADJUST"),
            }
        )

    for champ, info in impacts.items():
        sc = max(-1.0, min(1.0, info["score"]))
        info["score"] = round(sc, 3)
        info["matchup_shift_projection"] = round(sc * 0.45, 3)
        if sc >= 0.10:
            info["verdict"] = "BUFF"
        elif sc <= -0.10:
            info["verdict"] = "NERF"
        else:
            info["verdict"] = "ADJUST"

    ranked = sorted(
        [{"champion": c, **v} for c, v in impacts.items()],
        key=lambda x: -x["score"],
    )
    return {"champions_analyzed": len(ranked), "impacts": impacts, "ranked_impacts": ranked}


# ---------------------------------------------------------------------------
# Feature #23 : Synergie & Composition 5v5 (Entropie de Shannon AD/AP/True)
# ---------------------------------------------------------------------------
from .data_loader import load_role_roster  # noqa: E402


def _get_full_ally_catalog() -> dict[str, dict[str, float]]:
    """Charge les profils AD/AP/True/Frontline/Engage des ~169 champions LoL."""
    roster = load_role_roster()
    return {
        name: {
            "ad": float(info["ad"]),
            "ap": float(info["ap"]),
            "true": float(info["true"]),
            "frontline": float(info["frontline"]),
            "engage": float(info["engage"]),
            "early": float(info["early"]),
            "late": float(info["late"]),
        }
        for name, info in roster["champions"].items()
    }


ALLY_ROLE_ARCHETYPES: dict[str, dict[str, float]] = _get_full_ally_catalog()


def evaluate_teamcomp_synergy(
    candidate_top: str,
    allies: list[str],
    profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Évalue l'équilibre d'une compo 5v5 avec un Top Laner donné.

    Mesure :
    - Entropie de Shannon normalisée H(AD, AP, True) / log2(3) pour éviter les compos Full AD.
    - Score Frontline & Engage collectif.
    - Balance de courbe de puissance (Early / Late).
    """
    if candidate_top not in profiles:
        raise ValueError(f"Champion '{candidate_top}' inconnu.")

    members: list[dict[str, float]] = []
    p_top = profiles[candidate_top]
    members.append(
        {
            "ad": p_top["damage_profile"]["ad"],
            "ap": p_top["damage_profile"]["ap"],
            "true": p_top["damage_profile"]["true"],
            "frontline": p_top["stats"]["frontline"],
            "engage": p_top["stats"]["engage"],
            "early": p_top["stats"]["early"],
            "late": p_top["stats"]["late"],
        }
    )

    for ally in allies:
        if ally in ALLY_ROLE_ARCHETYPES:
            members.append(ALLY_ROLE_ARCHETYPES[ally])
        elif ally in profiles:
            pa = profiles[ally]
            members.append(
                {
                    "ad": pa["damage_profile"]["ad"],
                    "ap": pa["damage_profile"]["ap"],
                    "true": pa["damage_profile"]["true"],
                    "frontline": pa["stats"]["frontline"],
                    "engage": pa["stats"]["engage"],
                    "early": pa["stats"]["early"],
                    "late": pa["stats"]["late"],
                }
            )

    n = len(members)
    ad_share = sum(m["ad"] for m in members) / n
    ap_share = sum(m["ap"] for m in members) / n
    true_share = sum(m["true"] for m in members) / n

    # Entropie de Shannon normalisée sur (AD, AP, True)
    entropy = 0.0
    for prob in (ad_share, ap_share, true_share):
        if prob > 1e-9:
            entropy -= prob * math.log2(prob)
    norm_entropy = entropy / math.log2(3.0)

    avg_frontline = sum(m["frontline"] for m in members) / n
    avg_engage = sum(m["engage"] for m in members) / n
    frontline_score = min(1.0, avg_frontline / 5.5)
    engage_score = min(1.0, avg_engage / 5.5)

    # Pénalité sévère si compo quasi Full AD (> 82% AD)
    full_ad_penalty = 0.25 if ad_share > 0.82 else 0.0
    synergy_score = max(
        0.0,
        min(
            1.0,
            0.45 * norm_entropy + 0.30 * frontline_score + 0.25 * engage_score - full_ad_penalty,
        ),
    )

    warnings: list[str] = []
    if ad_share > 0.80:
        warnings.append("Risque Full AD (>80%) : l'ennemi va stack l'armure efficacement.")
    if avg_frontline < 3.8:
        warnings.append("Manque de Frontline : privilégier un Tank/Juggernaut (Ornn, Malphite, Tahm Kench).")
    if avg_engage < 4.0:
        warnings.append("Manque d'Engage en teamfight.")

    return {
        "candidate_top": candidate_top,
        "allies": allies,
        "damage_mix": {
            "ad_pct": round(ad_share * 100.0, 1),
            "ap_pct": round(ap_share * 100.0, 1),
            "true_pct": round(true_share * 100.0, 1),
        },
        "damage_shannon_entropy": round(norm_entropy, 4),
        "avg_frontline": round(avg_frontline, 2),
        "avg_engage": round(avg_engage, 2),
        "synergy_score": round(synergy_score, 4),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Feature #24 : Explication additive type SHAP linéaire de chaque recommandation
# ---------------------------------------------------------------------------
def explain_recommendation_shap(
    opponent: str,
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
    history: list[dict[str, Any]],
    allies: list[str] | None = None,
    patch_impacts: dict[str, dict[str, Any]] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Décompose le score final de chaque recommandation en contributions additives exactes (SHAP).

    Score_total = Base(50.0) + phi_matchup + phi_mastery + phi_synergy + phi_patch + phi_meta
    La somme exacte de la base et des 5 valeurs phi est toujours strictement égale au score final.
    """
    base_value = 50.0
    allies = allies or ["Lee Sin", "Yasuo", "Jinx", "Lulu"]
    patch_impacts = patch_impacts or {}

    # Winrate & expérience personnelle par champion
    champ_games: dict[str, list[int]] = {}
    for g in history:
        champ_games.setdefault(g["champion"], []).append(1 if g["won"] else 0)

    ranked: list[dict[str, Any]] = []
    for champ, data in sorted(matchups.items()):
        if opponent not in data["matchups"] or champ == opponent:
            continue
        raw_score = data["matchups"][opponent]
        # 1. Contribution Match-up Lane (centré à 3)
        phi_matchup = (raw_score - 3.0) * 11.0

        # 2. Contribution Maîtrise / Performance personnelle (Bayesian shrinké centré à 0.50)
        arr = champ_games.get(champ, [])
        wr_shrunk = (sum(arr) + 5.0) / (len(arr) + 10.0)
        phi_mastery = (wr_shrunk - 0.50) * 40.0

        # 3. Contribution Synergie 5v5 (centré à 0.60)
        syn = evaluate_teamcomp_synergy(champ, allies, profiles)
        phi_synergy = (syn["synergy_score"] - 0.60) * 20.0

        # 4. Contribution Patch Notes NLP (Buff/Nerf)
        p_info = patch_impacts.get(champ, {})
        phi_patch = float(p_info.get("score", 0.0)) * 8.0

        # 5. Contribution Méta Winrate actuel (centré à 0.50)
        meta_wr = profiles.get(champ, {}).get("meta", {}).get("win_rate", 0.50)
        phi_meta = (meta_wr - 0.50) * 150.0

        contributions = {
            "lane_matchup": round(phi_matchup, 2),
            "personal_mastery": round(phi_mastery, 2),
            "teamcomp_synergy": round(phi_synergy, 2),
            "patch_nlp_impact": round(phi_patch, 2),
            "meta_strength": round(phi_meta, 2),
        }
        total = round(base_value + sum(contributions.values()), 2)

        ranked.append(
            {
                "champion": champ,
                "matchup_score": raw_score,
                "composite_score": total,
                "base_value": base_value,
                "shap_contributions": contributions,
                "teamcomp_warnings": syn["warnings"],
            }
        )

    ranked.sort(key=lambda x: (-x["composite_score"], x["champion"]))
    return {
        "opponent": opponent,
        "allies": allies,
        "recommendations": ranked[:top_n],
    }


# ---------------------------------------------------------------------------
# Feature #25 : Générateur de Scouting Report & Coaching NLG basé sur les données
# ---------------------------------------------------------------------------
def generate_scouting_report(
    champion: str,
    opponent: str,
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Génère un plan de jeu concret pré-match (Early/Mid/Late, itemisation, condition de victoire)."""
    if champion not in profiles or opponent not in profiles:
        raise ValueError("Champion ou adversaire absent des profils.")

    pc = profiles[champion]
    po = profiles[opponent]
    sc = matchups.get(champion, {}).get("matchups", {}).get(opponent)

    early_diff = pc["stats"]["early"] - po["stats"]["early"]
    mid_diff = pc["stats"]["mid"] - po["stats"]["mid"]
    late_diff = pc["stats"]["late"] - po["stats"]["late"]

    if early_diff >= 2:
        early_plan = f"Avantage Early ({pc['stats']['early']} vs {po['stats']['early']}) : jouer agressif niveaux 1-3, prendre la priorité vague et zoner de l'XP."
    elif early_diff <= -2:
        early_plan = f"Désavantage Early ({pc['stats']['early']} vs {po['stats']['early']}) : laisser push la vague 1-3, préserver les PV et jouer autour du rebond."
    else:
        early_plan = f"Early disputé ({pc['stats']['early']} vs {po['stats']['early']}) : trades courts autour des cooldowns adverses."

    if late_diff >= 2:
        win_condition = f"Outscaling favorable en Late ({pc['stats']['late']} vs {po['stats']['late']}) : éviter le snowball adverse et jouer pour votre pic ({pc['power_spike']})."
    elif pc["stats"]["engage"] >= 8:
        win_condition = f"Condition Teamfight/Engage (Engage {pc['stats']['engage']}/10) : forcer les regroupements Dragon/Baron après 14 min."
    elif "splitpush" in pc["tags"]:
        win_condition = "Condition Splitpush Side-Lane : créer une pression constante en 1v1 à l'opposé de l'objectif neutre."
    else:
        win_condition = f"Capitaliser sur le Mid-Game ({pc['power_spike']}) pour sécuriser les plaques et l'Héraut."

    range_gap = po["range"] - pc["range"]
    lane_tactic = (
        f"Match-up Mêlée vs Distance (écart {range_gap} portée) : Second Wind + Bouclier de Doran, sacrifier quelques CS et all-in au niveau 6."
        if range_gap >= 200
        else "Match-up Mêlée vs Mêlée : contrôler les buissons et punir chaque dernier coup sur les sbires canons."
    )

    summary_lines = [
        f"=== SCOUTING REPORT : {champion} vs {opponent} (Score : {sc}/5) ===",
        f"Archétypes      : {pc['archetype']} vs {po['archetype']}",
        f"Power Spikes    : Vous ({pc['power_spike']}) | Adversaire ({po['power_spike']})",
        f"Item clé contre : {po['counter_item']}",
        f"Tactique Lane   : {lane_tactic}",
        f"Plan Early      : {early_plan}",
        f"Win Condition   : {win_condition}",
    ]

    return {
        "champion": champion,
        "opponent": opponent,
        "matchup_score": sc,
        "phase_deltas": {"early": early_diff, "mid": mid_diff, "late": late_diff},
        "recommended_counter_item": po["counter_item"],
        "early_plan": early_plan,
        "lane_tactic": lane_tactic,
        "win_condition": win_condition,
        "formatted_report": "\n".join(summary_lines),
    }
