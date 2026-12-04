"""Pilier 4 — Inférence Bayésienne, Monte Carlo & Analyse Causale (Features #16 à #20).

16. Estimation Bayésienne de Winrate (Beta-Binomial + Empirical Bayes Shrinkage + IC 95%).
17. Simulateur Monte Carlo de Saison Ranked (Trajectoires LP/MMR & Probabilité de Rang Cible).
18. Tests A/B Séquentiels (Wald SPRT + Bayes Factor) pour comparer deux builds ou champions.
19. Inférence Causale sur le Draft (Propensity Score Stratification & Average Treatment Effect ATE).
20. Détection de Tilt & Hot-Hand (Chaînes de Markov & Test de Runs de Wald-Wolfowitz).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Feature #16 : Estimation Bayésienne de Winrate (Empirical Bayes Shrinkage)
# ---------------------------------------------------------------------------
def bayesian_winrate_shrinkage(
    history: list[dict[str, Any]],
    prior_strength: float = 12.0,
) -> dict[str, Any]:
    """Corrige le biais des petits échantillons via un prior Beta-Binomial hiérarchique.

    La moyenne globale du joueur mu0 sert de prior (avec force `prior_strength` pseudo-parties),
    et fournit pour chaque champion le winrate brut, le winrate bayésien shrinké et
    l'intervalle de crédibilité à 95% (approximation normale/Wilson sur la loi Beta).
    """
    if not history:
        return {"global_winrate": 0.5, "prior_strength": prior_strength, "champions": []}

    total_wins = sum(1 for g in history if g["won"])
    global_wr = total_wins / len(history)
    alpha0 = prior_strength * global_wr
    beta0 = prior_strength * (1.0 - global_wr)

    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in history:
        stats[g["champion"]][1] += 1
        if g["won"]:
            stats[g["champion"]][0] += 1

    rows: list[dict[str, Any]] = []
    for champ, (wins, games) in sorted(stats.items()):
        raw_wr = wins / games
        a_post = alpha0 + wins
        b_post = beta0 + (games - wins)
        post_mean = a_post / (a_post + b_post)
        post_var = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
        post_sd = math.sqrt(post_var)
        ci_low = max(0.0, post_mean - 1.96 * post_sd)
        ci_high = min(1.0, post_mean + 1.96 * post_sd)
        rows.append(
            {
                "champion": champ,
                "games": games,
                "wins": wins,
                "raw_winrate": round(raw_wr, 4),
                "bayesian_winrate": round(post_mean, 4),
                "shrinkage_delta": round(post_mean - raw_wr, 4),
                "ci_95_low": round(ci_low, 4),
                "ci_95_high": round(ci_high, 4),
            }
        )

    rows.sort(key=lambda r: (-r["bayesian_winrate"], -r["games"]))
    return {
        "global_winrate": round(global_wr, 4),
        "prior_strength": prior_strength,
        "champions": rows,
    }


# ---------------------------------------------------------------------------
# Feature #17 : Simulateur Monte Carlo de Saison Ranked (LP / MMR Climbing)
# ---------------------------------------------------------------------------
def simulate_ranked_climb_monte_carlo(
    strategies: dict[str, float] | None = None,
    n_games: int = 150,
    n_simulations: int = 2000,
    start_lp: int = 1200,
    target_lp: int = 1600,
    lp_win: int = 22,
    lp_loss: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Simule N trajectoires de saison Ranked pour comparer plusieurs stratégies de draft.

    Exemple de stratégies comparées :
    - OTP Blind-Pick (winrate ~51.5%)
    - Pool Optimisé 3 Champions (winrate ~54.5%)
    - Full Counter-Pick + Ban Optimal (winrate ~56.5%)
    """
    if strategies is None:
        strategies = {
            "OTP_Blind_Pick": 0.515,
            "Pool_3_Optimise": 0.545,
            "Full_Counterpick_Suite": 0.565,
        }
    rng = random.Random(seed)
    results: dict[str, Any] = {}

    for name, wr in strategies.items():
        final_lps: list[int] = []
        reached_target = 0
        max_drawdowns: list[int] = []

        for _ in range(n_simulations):
            lp = start_lp
            peak = start_lp
            max_dd = 0
            hit = False
            for _ in range(n_games):
                if rng.random() < wr:
                    lp += lp_win
                else:
                    lp = max(0, lp - lp_loss)
                if lp > peak:
                    peak = lp
                dd = peak - lp
                if dd > max_dd:
                    max_dd = dd
                if lp >= target_lp:
                    hit = True
            final_lps.append(lp)
            max_drawdowns.append(max_dd)
            if hit:
                reached_target += 1

        final_lps.sort()
        p10 = final_lps[int(0.10 * n_simulations)]
        p50 = final_lps[int(0.50 * n_simulations)]
        p90 = final_lps[int(0.90 * n_simulations)]
        results[name] = {
            "assumed_winrate": wr,
            "prob_reach_target_pct": round(100.0 * reached_target / n_simulations, 2),
            "median_final_lp": p50,
            "p10_final_lp": p10,
            "p90_final_lp": p90,
            "mean_max_drawdown_lp": round(sum(max_drawdowns) / n_simulations, 1),
        }

    return {
        "n_games": n_games,
        "n_simulations": n_simulations,
        "start_lp": start_lp,
        "target_lp": target_lp,
        "strategies": results,
    }


# ---------------------------------------------------------------------------
# Feature #18 : Tests A/B Séquentiels (Wald SPRT + Bayes Factor)
# ---------------------------------------------------------------------------
def sequential_ab_test_sprt(
    history: list[dict[str, Any]],
    p0: float = 0.50,
    p1: float = 0.60,
    alpha: float = 0.05,
    beta: float = 0.20,
    variant_field: str = "build_variant",
) -> dict[str, Any]:
    """Effectue un test séquentiel de Wald (SPRT) + Bayes Factor entre deux variantes (A vs B).

    Permet d'arrêter l'expérience dès qu'une preuve statistique suffisante est atteinte
    sans souffrir du problème de *peeking* des tests p-value classiques.
    """
    # Calcule aussi les taux par variante (A vs B) + SPRT sur la variante expérimentale B
    by_variant: dict[str, list[int]] = defaultdict(list)
    for g in history:
        v = str(g.get(variant_field, "A_standard"))
        by_variant[v].append(1 if g["won"] else 0)

    variants = sorted(by_variant.keys())
    target_var = variants[-1] if variants else "B_experimental"
    outcomes = by_variant.get(target_var, [])

    upper_bound = math.log((1.0 - beta) / alpha)
    lower_bound = math.log(beta / (1.0 - alpha))

    llr = 0.0
    decision = "CONTINUE_TESTING"
    stopping_game = None
    trajectory: list[float] = []

    for idx, y in enumerate(outcomes, start=1):
        llr += math.log(p1 / p0) if y == 1 else math.log((1.0 - p1) / (1.0 - p0))
        trajectory.append(round(llr, 3))
        if decision == "CONTINUE_TESTING":
            if llr >= upper_bound:
                decision = "ACCEPT_H1_VARIANT_BETTER"
                stopping_game = idx
            elif llr <= lower_bound:
                decision = "ACCEPT_H0_NO_UPLIFT"
                stopping_game = idx

    # Bayes Factor BF10 = P(data | H1) / P(data | H0) = exp(LLR)
    bf10 = math.exp(max(-20.0, min(20.0, llr)))
    summary_variants = {
        v: {
            "games": len(arr),
            "wins": sum(arr),
            "winrate": round(sum(arr) / len(arr), 4) if arr else 0.0,
        }
        for v, arr in sorted(by_variant.items())
    }

    return {
        "tested_variant": target_var,
        "h0_winrate": p0,
        "h1_winrate": p1,
        "log_likelihood_ratio": round(llr, 4),
        "upper_threshold": round(upper_bound, 4),
        "lower_threshold": round(lower_bound, 4),
        "bayes_factor_bf10": round(bf10, 4),
        "decision": decision,
        "stopping_game": stopping_game,
        "variants_summary": summary_variants,
    }


# ---------------------------------------------------------------------------
# Feature #19 : Inférence Causale (Propensity Score Stratification & ATE)
# ---------------------------------------------------------------------------
def causal_counterpick_effect(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Estime l'effet causal réel (ATE) du Counter-Pick en contrôlant le confounder `mastery`.

    - Effet naïf : E[Y | T=1] - E[Y | T=0] (biaisé si le joueur pick ses mains différemment).
    - Propensity Score Stratification : découpe en strates de maîtrise (Faible / Moyenne / Haute)
      et pondère les différences intra-strates par la taille de chaque strate pour isoler l'ATE.
    """
    treated = [g for g in history if g["is_counterpick"]]
    control = [g for g in history if not g["is_counterpick"]]
    if not treated or not control:
        return {"naive_diff": 0.0, "causal_ate": 0.0, "strata": []}

    naive_t = sum(1 for g in treated if g["won"]) / len(treated)
    naive_c = sum(1 for g in control if g["won"]) / len(control)
    naive_diff = naive_t - naive_c

    # 3 strates de propension basées sur le confounder `mastery`
    def stratum_name(m: float) -> str:
        if m < 0.55:
            return "low_mastery (<0.55)"
        if m < 0.78:
            return "mid_mastery (0.55-0.78)"
        return "high_mastery (>=0.78)"

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in history:
        buckets[stratum_name(float(g["mastery"]))].append(g)

    ate_num = 0.0
    ate_den = 0
    strata_report: list[dict[str, Any]] = []

    for s_name in ["low_mastery (<0.55)", "mid_mastery (0.55-0.78)", "high_mastery (>=0.78)"]:
        rows = buckets.get(s_name, [])
        t_rows = [g for g in rows if g["is_counterpick"]]
        c_rows = [g for g in rows if not g["is_counterpick"]]
        if t_rows and c_rows:
            wr_t = sum(1 for g in t_rows if g["won"]) / len(t_rows)
            wr_c = sum(1 for g in c_rows if g["won"]) / len(c_rows)
            diff = wr_t - wr_c
            ate_num += len(rows) * diff
            ate_den += len(rows)
            propensity = len(t_rows) / len(rows)
            strata_report.append(
                {
                    "stratum": s_name,
                    "n_total": len(rows),
                    "propensity_p_counterpick": round(propensity, 3),
                    "wr_counterpick": round(wr_t, 4),
                    "wr_non_counterpick": round(wr_c, 4),
                    "stratum_effect": round(diff, 4),
                }
            )

    ate = ate_num / ate_den if ate_den > 0 else naive_diff
    confounding_bias = naive_diff - ate
    return {
        "naive_difference": round(naive_diff, 4),
        "causal_ate_counterpick": round(ate, 4),
        "estimated_confounding_bias": round(confounding_bias, 4),
        "interpretation": (
            f"Le counter-pick apporte un gain causal net estimé à {ate * 100:+.1f} pts de winrate "
            f"(après contrôle de la maîtrise champion)."
        ),
        "strata": strata_report,
    }


# ---------------------------------------------------------------------------
# Feature #20 : Détection de Tilt & Hot-Hand (Markov + Test de Wald-Wolfowitz)
# ---------------------------------------------------------------------------
def analyze_tilt_and_markov(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Détecte le tilt et l'effet Hot-Hand via :

    1. Matrice de transition de Markov d'ordre 1 et 2 : P(Win | Win), P(Win | Loss), P(Win | 2 Losses).
    2. Test de Runs de Wald-Wolfowitz (Z-score de regroupement des séries W/L).
    """
    seq = [1 if g["won"] else 0 for g in history]
    n = len(seq)
    if n < 5:
        return {"n_games": n, "tilt_detected": False}

    # Transitions d'ordre 1
    trans1 = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for a, b in zip(seq[:-1], seq[1:]):
        trans1[(a, b)] += 1

    p_win_after_win = trans1[(1, 1)] / max(1, trans1[(1, 0)] + trans1[(1, 1)])
    p_win_after_loss = trans1[(0, 1)] / max(1, trans1[(0, 0)] + trans1[(0, 1)])

    # Transition d'ordre 2 après 2 défaites consécutives (LL -> W)
    ll_total = 0
    ll_win = 0
    for i in range(2, n):
        if seq[i - 2] == 0 and seq[i - 1] == 0:
            ll_total += 1
            ll_win += seq[i]
    p_win_after_2_losses = ll_win / ll_total if ll_total > 0 else p_win_after_loss

    # Test de Runs de Wald-Wolfowitz
    runs = 1 + sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b)
    n1 = sum(seq)
    n0 = n - n1
    if n1 > 0 and n0 > 0:
        expected_runs = (2.0 * n1 * n0) / n + 1.0
        var_runs = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / ((n ** 2) * (n - 1.0))
        z_runs = (runs - expected_runs) / math.sqrt(max(var_runs, 1e-9))
    else:
        expected_runs = 1.0
        z_runs = 0.0

    # Tilt Drop = chute de winrate après 2 défaites vs après une victoire
    tilt_drop = p_win_after_win - p_win_after_2_losses
    tilt_alert = tilt_drop >= 0.08 or z_runs < -1.64

    return {
        "n_games": n,
        "markov_p_win_after_win": round(p_win_after_win, 4),
        "markov_p_win_after_loss": round(p_win_after_loss, 4),
        "markov_p_win_after_2_losses": round(p_win_after_2_losses, 4),
        "observed_runs": runs,
        "expected_runs": round(expected_runs, 2),
        "wald_wolfowitz_z": round(z_runs, 3),
        "tilt_drop_pct": round(tilt_drop * 100.0, 2),
        "tilt_alert": tilt_alert,
        "advice": (
            "Alerte Tilt détectée : faire une pause de 15 min après 2 défaites consécutives."
            if tilt_alert
            else "Série stable : pas d'effondrement statistique après une défaite."
        ),
    }
