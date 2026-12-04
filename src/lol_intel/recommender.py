"""Pilier 2 — Systèmes de Recommandation & Apprentissage de Préférences (Features #6 à #10).

6. Factorisation de Matrice (ALS / SGD régularisé L2) : imputation des match-ups manquants & facteurs latents.
7. Filtrage Collaboratif Champion-Champion (Similarité Cosinus & Pearson ajustée).
8. Content-Based Filtering (TF-IDF + vecteur d'attributs de champions + Cold Start).
9. Bandits Manchots Contextuels (Thompson Sampling Beta-Bernoulli & UCB1).
10. Modèles de Bradley-Terry (MLE) & Glicko-2 (Rating bayésien avec incertitude RD).
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any

from .data_loader import list_all_opponents


# ---------------------------------------------------------------------------
# Feature #6 : Factorisation de Matrice (SGD/ALS régularisé) + Imputation
# ---------------------------------------------------------------------------
def train_matrix_factorization(
    matchups: dict[str, dict[str, dict[str, int]]],
    n_factors: int = 3,
    lr: float = 0.02,
    reg: float = 0.08,
    epochs: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Factorise la matrice sparse (pool × adversaires) R ≈ μ + b_u + b_i + P_u · Q_i.

    Prédit les scores manquants (ex. Garen vs Tahm Kench, Darius vs Renekton)
    et renvoie la RMSE d'ajustement ainsi que les vecteurs latents des champions.
    """
    pool = sorted(matchups.keys())
    opponents = list_all_opponents(matchups)
    u_idx = {c: i for i, c in enumerate(pool)}
    i_idx = {o: j for j, o in enumerate(opponents)}

    observations: list[tuple[int, int, float]] = []
    missing_pairs: list[tuple[str, str]] = []
    for c in pool:
        for o in opponents:
            if c == o:
                continue
            if o in matchups[c]["matchups"]:
                observations.append((u_idx[c], i_idx[o], float(matchups[c]["matchups"][o])))
            else:
                missing_pairs.append((c, o))

    mu = sum(r for _, _, r in observations) / len(observations)
    rng = random.Random(seed)
    P = [[rng.uniform(-0.2, 0.2) for _ in range(n_factors)] for _ in pool]
    Q = [[rng.uniform(-0.2, 0.2) for _ in range(n_factors)] for _ in opponents]
    bu = [0.0] * len(pool)
    bi = [0.0] * len(opponents)

    for _ in range(epochs):
        rng.shuffle(observations)
        for u, i, r in observations:
            pred = mu + bu[u] + bi[i] + sum(P[u][k] * Q[i][k] for k in range(n_factors))
            err = r - pred
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            for k in range(n_factors):
                p_uk = P[u][k]
                q_ik = Q[i][k]
                P[u][k] += lr * (err * q_ik - reg * p_uk)
                Q[i][k] += lr * (err * p_uk - reg * q_ik)

    sq_err = 0.0
    for u, i, r in observations:
        pred = mu + bu[u] + bi[i] + sum(P[u][k] * Q[i][k] for k in range(n_factors))
        sq_err += (r - pred) ** 2
    rmse = math.sqrt(sq_err / len(observations))

    predictions: list[dict[str, Any]] = []
    for c, o in missing_pairs:
        u, i = u_idx[c], i_idx[o]
        raw = mu + bu[u] + bi[i] + sum(P[u][k] * Q[i][k] for k in range(n_factors))
        clamped = max(1.0, min(5.0, raw))
        predictions.append(
            {
                "champion": c,
                "opponent": o,
                "predicted_score": round(clamped, 2),
                "rounded_score": int(round(clamped)),
            }
        )
    predictions.sort(key=lambda x: (-x["predicted_score"], x["champion"], x["opponent"]))

    return {
        "n_factors": n_factors,
        "global_mean": round(mu, 3),
        "train_rmse": round(rmse, 4),
        "observed_entries": len(observations),
        "missing_entries_predicted": len(predictions),
        "missing_predictions": predictions,
        "champion_latent_factors": {
            pool[u]: [round(v, 3) for v in P[u]] for u in range(len(pool))
        },
    }


# ---------------------------------------------------------------------------
# Feature #7 : Filtrage Collaboratif Champion-Champion (Cosinus & Pearson)
# ---------------------------------------------------------------------------
def _pearson_similarity(vec_a: dict[str, int], vec_b: dict[str, int]) -> float:
    common = sorted(set(vec_a.keys()) & set(vec_b.keys()))
    if len(common) < 3:
        return 0.0
    mean_a = sum(vec_a[k] for k in common) / len(common)
    mean_b = sum(vec_b[k] for k in common) / len(common)
    num = sum((vec_a[k] - mean_a) * (vec_b[k] - mean_b) for k in common)
    den_a = math.sqrt(sum((vec_a[k] - mean_a) ** 2 for k in common))
    den_b = math.sqrt(sum((vec_b[k] - mean_b) ** 2 for k in common))
    return num / (den_a * den_b) if den_a > 0 and den_b > 0 else 0.0


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


def collaborative_champion_similarity(
    target_champion: str,
    matchups: dict[str, dict[str, dict[str, int]]],
) -> dict[str, Any]:
    """Compare un champion du pool aux autres via corrélation de Pearson sur les match-ups.

    - Similarité positive élevée : "champion jumeau" (mêmes forces/faiblesses).
    - Similarité négative élevée : "champion complémentaire" (couvre les faiblesses de l'autre).
    """
    if target_champion not in matchups:
        raise ValueError(f"Champion '{target_champion}' absent du pool.")
    target_vec = matchups[target_champion]["matchups"]
    sims: list[dict[str, Any]] = []
    for champ, data in matchups.items():
        if champ == target_champion:
            continue
        other_vec = data["matchups"]
        common = sorted(set(target_vec.keys()) & set(other_vec.keys()))
        pearson = _pearson_similarity(target_vec, other_vec)
        cos = _cosine_similarity(
            [float(target_vec[k]) for k in common],
            [float(other_vec[k]) for k in common],
        )
        sims.append(
            {
                "champion": champ,
                "pearson_corr": round(pearson, 4),
                "cosine_sim": round(cos, 4),
                "relationship": (
                    "Complémentaire idéal (anti-corrélé)"
                    if pearson < -0.15
                    else ("Jumeau de profil" if pearson > 0.25 else "Profil distinct")
                ),
            }
        )
    by_twin = sorted(sims, key=lambda x: -x["pearson_corr"])
    by_comp = sorted(sims, key=lambda x: x["pearson_corr"])
    return {
        "target": target_champion,
        "most_similar_twin": by_twin[0],
        "most_complementary_partner": by_comp[0],
        "all_similarities": by_twin,
    }


# ---------------------------------------------------------------------------
# Feature #8 : Content-Based Filtering (TF-IDF + Attributs + Cold Start)
# ---------------------------------------------------------------------------
def content_based_recommend(
    target_champion: str,
    profiles: dict[str, dict[str, Any]],
    matchups: dict[str, dict[str, dict[str, int]]] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Recommande des champions par similarité de contenu (stats numériques + TF-IDF des tags).

    Permet également le Cold Start : estime les scores de match-up d'un champion
    qui n'est pas encore dans le pool en pondérant les k plus proches voisins du pool.
    """
    if target_champion not in profiles:
        raise ValueError(f"Champion '{target_champion}' absent des profils.")

    all_champs = sorted(profiles.keys())
    # Construction TF-IDF sur tags + archétype
    docs: dict[str, list[str]] = {}
    df: Counter[str] = Counter()
    for c in all_champs:
        tokens = [profiles[c]["archetype"].lower()] + [t.lower() for t in profiles[c]["tags"]]
        docs[c] = tokens
        for tok in set(tokens):
            df[tok] += 1

    vocab = sorted(df.keys())
    n_docs = len(all_champs)

    def champ_vector(c: str) -> list[float]:
        p = profiles[c]
        st = p["stats"]
        dmg = p["damage_profile"]
        num_vec = [
            dmg["ad"],
            dmg["ap"],
            dmg["true"],
            p["range"] / 550.0,
            st["cc"] / 10.0,
            st["mobility"] / 10.0,
            st["sustain"] / 10.0,
            st["frontline"] / 10.0,
            st["engage"] / 10.0,
            st["waveclear"] / 10.0,
            st["early"] / 10.0,
            st["mid"] / 10.0,
            st["late"] / 10.0,
        ]
        counts = Counter(docs[c])
        tfidf_vec = [
            (counts[tok] / len(docs[c])) * math.log((n_docs + 1) / (df[tok] + 1) + 1.0)
            for tok in vocab
        ]
        return num_vec + tfidf_vec

    vectors = {c: champ_vector(c) for c in all_champs}
    t_vec = vectors[target_champion]

    neighbors = []
    for c in all_champs:
        if c == target_champion:
            continue
        sim = _cosine_similarity(t_vec, vectors[c])
        neighbors.append(
            {
                "champion": c,
                "content_similarity": round(sim, 4),
                "archetype": profiles[c]["archetype"],
                "in_player_pool": profiles[c]["in_player_pool"],
            }
        )
    neighbors.sort(key=lambda x: -x["content_similarity"])

    # Cold-start : prédiction de 5 match-ups clés si le champion n'est pas dans le pool
    cold_start_est: dict[str, float] = {}
    if matchups and target_champion not in matchups:
        pool_neighbors = [n for n in neighbors if n["champion"] in matchups][:3]
        sample_opps = ["Aatrox", "Darius", "Jax", "Teemo", "Ornn"]
        for opp in sample_opps:
            num = 0.0
            den = 0.0
            for nb in pool_neighbors:
                sc = matchups[nb["champion"]]["matchups"].get(opp)
                if sc is not None:
                    num += nb["content_similarity"] * sc
                    den += nb["content_similarity"]
            if den > 0:
                cold_start_est[opp] = round(num / den, 2)

    return {
        "target": target_champion,
        "archetype": profiles[target_champion]["archetype"],
        "similar_champions": neighbors[:top_n],
        "cold_start_matchup_estimates": cold_start_est,
    }


# ---------------------------------------------------------------------------
# Feature #9 : Bandits Manchots Contextuels (Thompson Sampling & UCB1)
# ---------------------------------------------------------------------------
def contextual_bandit_pick(
    opponent: str,
    matchups: dict[str, dict[str, dict[str, int]]],
    history: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Recommande un pick via Thompson Sampling (Beta) et UCB1 avec prior informatif.

    Le prior Beta(alpha0, beta0) est initialisé par le score théorique de match-up
    (prior faible équivalent à 4 pseudo-parties), puis mis à jour par l'historique réel
    du joueur (données globales sur le champion + bonus spécifique contre cet adversaire).
    """
    rng = random.Random(seed)
    candidates = [
        c for c in sorted(matchups.keys()) if opponent in matchups[c]["matchups"] and c != opponent
    ]
    if not candidates:
        raise ValueError(f"Aucun champion du pool trouvé contre '{opponent}'.")

    total_games = max(1, len(history))
    arms: list[dict[str, Any]] = []

    for champ in candidates:
        sc = matchups[champ]["matchups"][opponent]
        # Prior informatif issu du score théorique de match-up
        prior_wr = 0.50 + 0.045 * (sc - 3.0)
        alpha = 4.0 * prior_wr
        beta = 4.0 * (1.0 - prior_wr)

        # Observations réelles : poids 1.0 sur le champion, poids 2.0 sur ce match-up précis
        wins = 0.0
        n_obs = 0.0
        for g in history:
            if g["champion"] == champ:
                w = 2.0 if g["opponent"] == opponent else 0.5
                n_obs += w
                if g["won"]:
                    wins += w
                    alpha += w
                else:
                    beta += w

        posterior_mean = alpha / (alpha + beta)
        thompson_sample = rng.betavariate(alpha, beta)
        ucb1 = posterior_mean + math.sqrt(2.0 * math.log(total_games + 1.0) / (n_obs + 4.0))

        arms.append(
            {
                "champion": champ,
                "matchup_score": sc,
                "alpha": round(alpha, 2),
                "beta": round(beta, 2),
                "posterior_mean_wr": round(posterior_mean, 4),
                "thompson_sample": round(thompson_sample, 4),
                "ucb1_score": round(ucb1, 4),
                "effective_games": round(n_obs, 1),
            }
        )

    best_ts = max(arms, key=lambda x: x["thompson_sample"])
    best_ucb = max(arms, key=lambda x: x["ucb1_score"])
    arms.sort(key=lambda x: -x["ucb1_score"])
    return {
        "opponent": opponent,
        "thompson_recommended": best_ts["champion"],
        "ucb1_recommended": best_ucb["champion"],
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Feature #10 : Bradley-Terry (MLE) & Glicko-2 (Rating avec incertitude RD)
# ---------------------------------------------------------------------------
def compute_bradley_terry_and_glicko2(
    matchups: dict[str, dict[str, dict[str, int]]],
    history: list[dict[str, Any]],
    bt_iterations: int = 100,
) -> dict[str, Any]:
    """Calcule deux systèmes de classement complémentaires :

    1. Bradley-Terry (Maximum Likelihood par algorithme MM) sur la matrice de duels du pool.
    2. Glicko-2 séquentiel (Rating R, Rating Deviation RD, Volatility σ) sur l'historique réel.
    """
    # --- Partie A : Bradley-Terry sur le pool ---
    pool = sorted(matchups.keys())
    n = len(pool)
    wins_mat = [[0.0] * n for _ in range(n)]
    n_mat = [[0.0] * n for _ in range(n)]

    for i, ci in enumerate(pool):
        for j, cj in enumerate(pool):
            if i == j:
                continue
            sc = matchups[ci]["matchups"].get(cj)
            if sc is not None:
                p = 0.5 + 0.08 * (sc - 3.0)
                wins_mat[i][j] += p
                wins_mat[j][i] += 1.0 - p
                n_mat[i][j] += 1.0
                n_mat[j][i] += 1.0

    strengths = [1.0] * n
    for _ in range(bt_iterations):
        new_s = []
        for i in range(n):
            w_i = sum(wins_mat[i])
            denom = sum(
                n_mat[i][j] / (strengths[i] + strengths[j])
                for j in range(n)
                if j != i and n_mat[i][j] > 0
            )
            new_s.append(w_i / denom if denom > 0 else 1.0)
        geom = math.exp(sum(math.log(max(v, 1e-9)) for v in new_s) / n)
        strengths = [v / geom for v in new_s]

    bt_ranking = sorted(
        [
            {
                "champion": pool[i],
                "bt_strength": round(strengths[i], 4),
                "elo_equivalent": round(1500.0 + 400.0 * math.log10(max(strengths[i], 1e-9)), 1),
            }
            for i in range(n)
        ],
        key=lambda x: -x["bt_strength"],
    )

    # --- Partie B : Glicko-2 sur l'historique personnel ---
    SCALE = 173.7178
    TAU = 0.5

    def g_func(phi: float) -> float:
        return 1.0 / math.sqrt(1.0 + 3.0 * (phi ** 2) / (math.pi ** 2))

    def e_func(mu: float, mu_j: float, phi_j: float) -> float:
        return 1.0 / (1.0 + math.exp(-g_func(phi_j) * (mu - mu_j)))

    ratings: dict[str, dict[str, float]] = {
        c: {"mu": 0.0, "phi": 350.0 / SCALE, "sigma": 0.06, "games": 0}
        for c in pool
    }
    # Regroupe l'historique par période (blocs de 20 parties)
    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for g in history:
        c = g["champion"]
        if c not in ratings:
            continue
        # Adversaire modélisé par un rating proportionnel au score inversé de match-up
        opp_mu = -(g["matchup_score"] - 3.0) * 0.35
        opp_phi = 150.0 / SCALE
        grouped[c].append((opp_mu, opp_phi, 1.0 if g["won"] else 0.0))

    glicko_ranking: list[dict[str, Any]] = []
    for c in pool:
        st = ratings[c]
        matches = grouped[c]
        mu, phi, sigma = st["mu"], st["phi"], st["sigma"]
        if matches:
            v_inv = 0.0
            delta_sum = 0.0
            for mu_j, phi_j, outcome in matches:
                g_val = g_func(phi_j)
                e_val = e_func(mu, mu_j, phi_j)
                v_inv += (g_val ** 2) * e_val * (1.0 - e_val)
                delta_sum += g_val * (outcome - e_val)
            v = 1.0 / max(v_inv, 1e-6)
            phi_star = math.sqrt(phi ** 2 + sigma ** 2)
            phi_new = 1.0 / math.sqrt(1.0 / (phi_star ** 2) + 1.0 / v)
            mu_new = mu + (phi_new ** 2) * delta_sum
            mu, phi = mu_new, phi_new
        r_display = 1500.0 + SCALE * mu
        rd_display = SCALE * phi
        glicko_ranking.append(
            {
                "champion": c,
                "glicko2_rating": round(r_display, 1),
                "rating_deviation_rd": round(rd_display, 1),
                "conservative_rating_95": round(r_display - 1.96 * rd_display, 1),
                "games_played": len(matches),
            }
        )

    glicko_ranking.sort(key=lambda x: -x["conservative_rating_95"])
    return {
        "bradley_terry_pool": bt_ranking,
        "glicko2_personal": glicko_ranking,
    }
