"""Pilier 1 — Théorie des Jeux & Optimisation Combinatoire (Features #1 à #5).

1. Équilibre de Nash en stratégies mixtes (Jeu à somme nulle via Fictitious Play).
2. Optimiseur de Blind Pick (Maximin, Minimax Regret de Savage, Critère de Hurwicz).
3. Optimisation de Champion Pool minimal (Weighted Set Cover / Knapsack combinatoire).
4. Recommandateur de Ban optimal (Counterfactual Expected Utility Gain).
5. Solveur de Draft Blue vs Red (Arbre Minimax avec élagage Alpha-Beta).
"""

from __future__ import annotations

import itertools
from typing import Any

from .data_loader import list_all_opponents, score_to_payoff, score_to_winrate


# ---------------------------------------------------------------------------
# Feature #1 : Équilibre de Nash en stratégies mixtes (Zero-Sum Fictitious Play)
# ---------------------------------------------------------------------------
def build_zero_sum_matrix(
    matchups: dict[str, dict[str, dict[str, int]]],
) -> tuple[list[str], list[list[float]]]:
    """Construit la matrice anti-symétrique A[i][j] = avantage de i contre j sur le pool."""
    champs = sorted(matchups.keys())
    n = len(champs)
    matrix = [[0.0] * n for _ in range(n)]
    for i, ci in enumerate(champs):
        for j, cj in enumerate(champs):
            if i == j:
                matrix[i][j] = 0.0
                continue
            s_ij = matchups[ci]["matchups"].get(cj)
            s_ji = matchups[cj]["matchups"].get(ci)
            if s_ij is not None and s_ji is not None:
                # Anti-symétrisation propre pour obtenir un jeu strictement à somme nulle
                matrix[i][j] = (score_to_payoff(s_ij) - score_to_payoff(s_ji)) / 2.0
            elif s_ij is not None:
                matrix[i][j] = score_to_payoff(s_ij)
            elif s_ji is not None:
                matrix[i][j] = -score_to_payoff(s_ji)
            else:
                matrix[i][j] = 0.0
    return champs, matrix


def compute_nash_equilibrium(
    matchups: dict[str, dict[str, dict[str, int]]],
    iterations: int = 3000,
) -> dict[str, Any]:
    """Approche l'équilibre de Nash d'un jeu à somme nulle via Brown's Fictitious Play.

    Dans un duel symétrique de counter-picks entre champions du pool, la stratégie
    mixte optimale p* garantit une espérance de gain >= 0 contre toute réponse.
    """
    champs, A = build_zero_sum_matrix(matchups)
    n = len(champs)
    row_counts = [0] * n
    col_counts = [0] * n
    row_payoff_acc = [0.0] * n
    col_payoff_acc = [0.0] * n

    # Initialisation déterministe : premier champion
    r_idx = 0
    c_idx = 0
    for _ in range(iterations):
        row_counts[r_idx] += 1
        col_counts[c_idx] += 1
        for i in range(n):
            row_payoff_acc[i] += A[i][c_idx]
        for j in range(n):
            col_payoff_acc[j] += A[r_idx][j]

        # Meilleure réponse du joueur Ligne (maximise) et Colonne (minimise)
        r_idx = max(range(n), key=lambda i: row_payoff_acc[i])
        c_idx = min(range(n), key=lambda j: col_payoff_acc[j])

    p_row = [c / iterations for c in row_counts]
    p_col = [c / iterations for c in col_counts]
    # Moyenne symétrique des stratégies mixtes
    mixed = [(p_row[i] + p_col[i]) / 2.0 for i in range(n)]
    total = sum(mixed) or 1.0
    mixed = [round(v / total, 4) for v in mixed]

    # Calcul de la valeur du jeu et du gap d'exploitabilité (NashConv)
    ev_against_col = [sum(A[i][j] * p_col[j] for j in range(n)) for i in range(n)]
    ev_against_row = [sum(p_row[i] * A[i][j] for i in range(n)) for j in range(n)]
    game_value = sum(p_row[i] * ev_against_col[i] for i in range(n))
    exploitability = max(ev_against_col) - min(ev_against_row)

    strategy = sorted(
        [(champs[i], mixed[i]) for i in range(n)],
        key=lambda x: (-x[1], x[0]),
    )
    return {
        "champions": champs,
        "mixed_strategy": dict(strategy),
        "support": [c for c, prob in strategy if prob >= 0.02],
        "game_value": round(game_value, 5),
        "exploitability_gap": round(exploitability, 4),
        "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# Feature #2 : Optimiseur de Blind Pick (Maximin / Savage Regret / Hurwicz)
# ---------------------------------------------------------------------------
def optimize_blind_pick(
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
    hurwicz_alpha: float = 0.35,
) -> list[dict[str, Any]]:
    """Classe les meilleurs Blind Picks selon 4 critères de théorie de la décision.

    - Maximin (Wald) : pire score subi (sécurité maximale)
    - Espérance pondérée par Pick Rate méta
    - Hurwicz : alpha * max + (1 - alpha) * min
    - Minimax Regret (Savage) : regret maximal par rapport au meilleur counter du pool
    """
    opponents = list_all_opponents(matchups)
    # Meilleur score atteignable contre chaque adversaire
    best_per_opp: dict[str, int] = {}
    for opp in opponents:
        scores_opp = [
            data["matchups"][opp]
            for data in matchups.values()
            if opp in data["matchups"]
        ]
        best_per_opp[opp] = max(scores_opp) if scores_opp else 3

    results: list[dict[str, Any]] = []
    for champ, data in matchups.items():
        m = data["matchups"]
        scores = list(m.values())
        worst_score = min(scores)
        best_score = max(scores)
        hurwicz = hurwicz_alpha * best_score + (1.0 - hurwicz_alpha) * worst_score

        # Regret de Savage : max_opp (best_pool_score(opp) - score(champ, opp))
        regrets = [best_per_opp[opp] - sc for opp, sc in m.items()]
        max_regret = max(regrets)
        mean_regret = sum(regrets) / len(regrets)

        # Espérance pondérée par le pick rate de la méta + taux de match-ups difficiles (<= 2)
        weighted_sum = 0.0
        weight_total = 0.0
        hard_weight = 0.0
        for opp, sc in m.items():
            pr = profiles.get(opp, {}).get("meta", {}).get("pick_rate", 0.025)
            weighted_sum += pr * sc
            weight_total += pr
            if sc <= 2:
                hard_weight += pr

        expected_score = weighted_sum / weight_total if weight_total else sum(scores) / len(scores)
        hard_matchup_prob = hard_weight / weight_total if weight_total else 0.0

        # Score composite de Blind Pick [0..100]
        blind_safety = (
            30.0 * (expected_score / 5.0)
            + 25.0 * (worst_score / 5.0)
            + 20.0 * (1.0 - hard_matchup_prob)
            + 15.0 * (hurwicz / 5.0)
            + 10.0 * (1.0 - max_regret / 4.0)
        )
        results.append(
            {
                "champion": champ,
                "blind_pick_index": round(blind_safety, 2),
                "expected_score": round(expected_score, 3),
                "expected_winrate": round(score_to_winrate(expected_score), 4),
                "wald_min": worst_score,
                "hurwicz_score": round(hurwicz, 3),
                "savage_max_regret": max_regret,
                "savage_mean_regret": round(mean_regret, 3),
                "hard_matchup_risk": round(hard_matchup_prob, 4),
            }
        )

    results.sort(key=lambda r: (-r["blind_pick_index"], r["champion"]))
    return results


# ---------------------------------------------------------------------------
# Feature #3 : Optimisation de Champion Pool minimal (Weighted Set Cover)
# ---------------------------------------------------------------------------
def optimize_champion_pool(
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
    pool_size: int = 3,
    min_counter_score: int = 4,
) -> dict[str, Any]:
    """Trouve le sous-ensemble exact de `pool_size` champions maximisant la couverture méta.

    Résout le problème de Weighted Maximum Coverage par recherche combinatoire exacte
    sur le pool du joueur.
    """
    champs = sorted(matchups.keys())
    pool_size = max(1, min(pool_size, len(champs)))
    opponents = list_all_opponents(matchups)
    total_pr = sum(profiles.get(o, {}).get("meta", {}).get("pick_rate", 0.025) for o in opponents)

    best_combo: tuple[str, ...] = ()
    best_obj = -1.0
    best_metrics: dict[str, Any] = {}

    for combo in itertools.combinations(champs, pool_size):
        covered_pr = 0.0
        covered_count = 0
        expected_best_score = 0.0
        worst_best_score = 5
        uncovered: list[str] = []

        for opp in opponents:
            pr = profiles.get(opp, {}).get("meta", {}).get("pick_rate", 0.025)
            scores = [matchups[c]["matchups"][opp] for c in combo if opp in matchups[c]["matchups"]]
            best_sc = max(scores) if scores else 3
            expected_best_score += pr * best_sc
            worst_best_score = min(worst_best_score, best_sc)
            if best_sc >= min_counter_score:
                covered_pr += pr
                covered_count += 1
            else:
                uncovered.append(opp)

        coverage_ratio = covered_pr / total_pr if total_pr else 0.0
        weighted_avg = expected_best_score / total_pr if total_pr else 0.0
        # Objectif combiné : priorité couverture méta, départage par score moyen pondéré
        obj = coverage_ratio * 100.0 + weighted_avg * 10.0 + worst_best_score * 2.0
        if obj > best_obj:
            best_obj = obj
            best_combo = combo
            best_metrics = {
                "optimal_pool": list(combo),
                "pool_size": pool_size,
                "meta_coverage_pct": round(coverage_ratio * 100.0, 2),
                "opponents_countered": covered_count,
                "total_opponents": len(opponents),
                "expected_best_score": round(weighted_avg, 3),
                "expected_winrate": round(score_to_winrate(weighted_avg), 4),
                "worst_case_score": worst_best_score,
                "uncovered_opponents": uncovered,
            }

    return best_metrics


# ---------------------------------------------------------------------------
# Feature #4 : Recommandateur de Ban optimal (Expected Utility Gain)
# ---------------------------------------------------------------------------
def recommend_optimal_bans(
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
    player_pool: list[str] | None = None,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Calcule le gain contrefactuel d'espérance de winrate si l'on bannit chaque adversaire.

    Si l'on bannit `opp`, sa probabilité d'être pick est redistribuée proportionnellement
    sur les autres adversaires. Les champions à fort pick rate ET faibles scores de réponse
    produisent le plus grand Expected Utility Gain (EUG).
    """
    active_pool = player_pool or sorted(matchups.keys())
    opponents = list_all_opponents(matchups)

    opp_best: dict[str, tuple[int, str]] = {}
    opp_pr: dict[str, float] = {}
    for opp in opponents:
        candidates = [
            (matchups[c]["matchups"][opp], c)
            for c in active_pool
            if c in matchups and opp in matchups[c]["matchups"]
        ]
        if not candidates:
            continue
        best_sc, best_champ = max(candidates, key=lambda x: (x[0], x[1]))
        opp_best[opp] = (best_sc, best_champ)
        opp_pr[opp] = profiles.get(opp, {}).get("meta", {}).get("pick_rate", 0.025)

    total_pr = sum(opp_pr.values())
    baseline_ev = sum(opp_pr[o] * score_to_winrate(opp_best[o][0]) for o in opp_best) / total_pr

    ban_rankings: list[dict[str, Any]] = []
    for opp in opp_best:
        rem_pr = total_pr - opp_pr[opp]
        if rem_pr <= 0:
            continue
        new_ev = (
            sum(
                opp_pr[o] * score_to_winrate(opp_best[o][0])
                for o in opp_best
                if o != opp
            )
            / rem_pr
        )
        wr_gain = new_ev - baseline_ev
        # Score de menace combinant gain d'espérance + faiblesse du pool + pick rate
        sc, best_resp = opp_best[opp]
        threat_score = wr_gain * 10000.0 + (5 - sc) * opp_pr[opp] * 100.0
        ban_rankings.append(
            {
                "ban_target": opp,
                "expected_wr_gain_pct": round(wr_gain * 100.0, 4),
                "threat_index": round(threat_score, 3),
                "meta_pick_rate_pct": round(opp_pr[opp] * 100.0, 2),
                "best_pool_score": sc,
                "best_pool_answer": best_resp,
            }
        )

    ban_rankings.sort(key=lambda r: (-r["expected_wr_gain_pct"], -r["meta_pick_rate_pct"]))
    return ban_rankings[:top_n]


# ---------------------------------------------------------------------------
# Feature #5 : Solveur de Draft Blue vs Red (Minimax avec élagage Alpha-Beta)
# ---------------------------------------------------------------------------
def solve_draft_alpha_beta(
    matchups: dict[str, dict[str, dict[str, int]]],
    profiles: dict[str, dict[str, Any]],
    candidate_pool: list[str] | None = None,
    bans_per_side: int = 1,
) -> dict[str, Any]:
    """Simule un draft Top Lane complet Blue vs Red (Ban Blue -> Ban Red -> Pick Blue -> Pick Red).

    Utilise un arbre de jeu Minimax avec élagage Alpha-Beta pour trouver :
    - le ban optimal de Blue (anticipant le ban de Red et le counter-pick de Red),
    - le blind-pick optimal de Blue,
    - le counter-pick optimal de Red,
    ainsi que le nombre de nœuds explorés vs élagués.
    """
    champs, A = build_zero_sum_matrix(matchups)
    if candidate_pool:
        indices = [champs.index(c) for c in candidate_pool if c in champs]
    else:
        indices = list(range(len(champs)))

    # Ordonnancement heuristique (move ordering) pour maximiser l'élagage Alpha-Beta
    meta_scores = [profiles.get(champs[i], {}).get("meta", {}).get("win_rate", 0.5) for i in range(len(champs))]
    indices.sort(key=lambda i: -meta_scores[i])

    # Phases du draft : ("ban", BLUE), ("ban", RED), ..., ("pick", BLUE), ("pick", RED)
    phases: list[tuple[str, str]] = []
    for _ in range(bans_per_side):
        phases.append(("ban", "BLUE"))
        phases.append(("ban", "RED"))
    phases.append(("pick", "BLUE"))
    phases.append(("pick", "RED"))

    stats = {"nodes_evaluated": 0, "alpha_beta_prunes": 0}

    def minimax(
        step: int,
        banned: frozenset[int],
        blue_pick: int | None,
        red_pick: int | None,
        alpha: float,
        beta: float,
    ) -> tuple[float, list[tuple[str, str, str]]]:
        stats["nodes_evaluated"] += 1
        if step == len(phases):
            assert blue_pick is not None and red_pick is not None
            # Payoff Blue = avantage matchup + léger bonus méta winrate
            val = A[blue_pick][red_pick] + 0.5 * (meta_scores[blue_pick] - meta_scores[red_pick])
            return val, []

        action, side = phases[step]
        available = [i for i in indices if i not in banned and i != blue_pick and i != red_pick]

        if side == "BLUE":
            best_val = -1e9
            best_line: list[tuple[str, str, str]] = []
            for idx in available:
                if action == "ban":
                    val, line = minimax(step + 1, banned | {idx}, blue_pick, red_pick, alpha, beta)
                else:
                    val, line = minimax(step + 1, banned, idx, red_pick, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_line = [(side, action, champs[idx])] + line
                alpha = max(alpha, best_val)
                if beta <= alpha:
                    stats["alpha_beta_prunes"] += 1
                    break
            return best_val, best_line
        else:
            best_val = 1e9
            best_line = []
            for idx in available:
                if action == "ban":
                    val, line = minimax(step + 1, banned | {idx}, blue_pick, red_pick, alpha, beta)
                else:
                    val, line = minimax(step + 1, banned, blue_pick, idx, alpha, beta)
                if val < best_val:
                    best_val = val
                    best_line = [(side, action, champs[idx])] + line
                beta = min(beta, best_val)
                if beta <= alpha:
                    stats["alpha_beta_prunes"] += 1
                    break
            return best_val, best_line

    optimal_val, sequence = minimax(0, frozenset(), None, None, -1e9, 1e9)
    return {
        "optimal_blue_value": round(optimal_val, 4),
        "optimal_sequence": [
            {"side": s, "action": a, "champion": c} for s, a, c in sequence
        ],
        "nodes_evaluated": stats["nodes_evaluated"],
        "alpha_beta_prunes": stats["alpha_beta_prunes"],
    }
