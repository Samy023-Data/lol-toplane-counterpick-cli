"""Suite de tests unitaires couvrant les 30 briques de LoL Draft Intelligence."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from lol_intel.api_server import DraftAPIService
from lol_intel.dashboard_builder import build_dashboard_html, compute_full_analytics_bundle
from lol_intel.data_loader import (
    list_all_opponents,
    load_match_history,
    load_matchups,
    load_patch_notes,
    load_profiles,
)
from lol_intel.engineering import (
    MatchHistoryStore,
    RiotDataDragonClient,
    TokenBucketRateLimiter,
    compute_meta_drift,
)
from lol_intel.game_theory import (
    compute_nash_equilibrium,
    optimize_blind_pick,
    optimize_champion_pool,
    recommend_optimal_bans,
    solve_draft_alpha_beta,
)
from lol_intel.graph_analytics import (
    build_counter_graph,
    compute_betweenness_centrality,
    compute_pagerank_dominance,
    detect_meta_communities,
    detect_rock_paper_scissors_cycles,
    export_graph_dot,
    export_graph_graphml,
    shortest_counter_chain,
)
from lol_intel.nlp_explain import (
    evaluate_teamcomp_synergy,
    explain_recommendation_shap,
    fuzzy_resolve_champion,
    generate_scouting_report,
    levenshtein_distance,
    parse_patch_notes_nlp,
)
from lol_intel.recommender import (
    collaborative_champion_similarity,
    compute_bradley_terry_and_glicko2,
    content_based_recommend,
    contextual_bandit_pick,
    train_matrix_factorization,
)
from lol_intel.statistics_causal import (
    analyze_tilt_and_markov,
    bayesian_winrate_shrinkage,
    causal_counterpick_effect,
    sequential_ab_test_sprt,
    simulate_ranked_climb_monte_carlo,
)


class TestAll30LoLIntelFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matchups = load_matchups()
        cls.profiles = load_profiles()
        cls.patch_text = load_patch_notes()
        cls.history = load_match_history()
        cls.opponents = list_all_opponents(cls.matchups)
        cls.graph = build_counter_graph(cls.matchups, min_score=4)

    # --- PILIER 1 : THÉORIE DES JEUX (#1 - #5) ---
    def test_01_nash_equilibrium(self) -> None:
        res = compute_nash_equilibrium(self.matchups, iterations=1500)
        self.assertAlmostEqual(sum(res["mixed_strategy"].values()), 1.0, places=2)
        self.assertGreaterEqual(len(res["support"]), 1)
        self.assertLess(abs(res["game_value"]), 0.2)

    def test_02_blind_pick_optimizer(self) -> None:
        res = optimize_blind_pick(self.matchups, self.profiles)
        self.assertEqual(len(res), len(self.matchups))
        indices = [r["blind_pick_index"] for r in res]
        self.assertEqual(indices, sorted(indices, reverse=True))
        self.assertTrue(all(1 <= r["wald_min"] <= 5 for r in res))

    def test_03_optimal_champion_pool(self) -> None:
        res = optimize_champion_pool(self.matchups, self.profiles, pool_size=3)
        self.assertEqual(len(res["optimal_pool"]), 3)
        self.assertGreater(res["meta_coverage_pct"], 80.0)

    def test_04_optimal_ban_recommender(self) -> None:
        res = recommend_optimal_bans(self.matchups, self.profiles, top_n=5)
        self.assertEqual(len(res), 5)
        gains = [r["expected_wr_gain_pct"] for r in res]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_05_draft_alpha_beta_solver(self) -> None:
        res = solve_draft_alpha_beta(self.matchups, self.profiles, bans_per_side=1)
        self.assertEqual(len(res["optimal_sequence"]), 4)
        self.assertGreater(res["alpha_beta_prunes"], 0)
        chosen = [s["champion"] for s in res["optimal_sequence"]]
        self.assertEqual(len(chosen), len(set(chosen)))

    # --- PILIER 2 : RECOMMANDATION (#6 - #10) ---
    def test_06_matrix_factorization_als(self) -> None:
        res = train_matrix_factorization(self.matchups, epochs=200)
        self.assertLess(res["train_rmse"], 0.9)
        self.assertGreater(res["missing_entries_predicted"], 0)
        for p in res["missing_predictions"]:
            self.assertTrue(1.0 <= p["predicted_score"] <= 5.0)

    def test_07_collaborative_filtering(self) -> None:
        res = collaborative_champion_similarity("Garen", self.matchups)
        self.assertEqual(res["target"], "Garen")
        self.assertEqual(len(res["all_similarities"]), len(self.matchups) - 1)

    def test_08_content_based_and_cold_start(self) -> None:
        res = content_based_recommend("Aatrox", self.profiles, self.matchups, top_n=5)
        self.assertEqual(len(res["similar_champions"]), 5)
        self.assertGreater(len(res["cold_start_matchup_estimates"]), 0)

    def test_09_contextual_bandits_ts_ucb1(self) -> None:
        res = contextual_bandit_pick("Darius", self.matchups, self.history)
        self.assertIn(res["thompson_recommended"], self.matchups)
        self.assertIn(res["ucb1_recommended"], self.matchups)
        self.assertTrue(all(0.0 <= a["posterior_mean_wr"] <= 1.0 for a in res["arms"]))

    def test_10_bradley_terry_and_glicko2(self) -> None:
        res = compute_bradley_terry_and_glicko2(self.matchups, self.history)
        self.assertEqual(len(res["bradley_terry_pool"]), len(self.matchups))
        self.assertEqual(len(res["glicko2_personal"]), len(self.matchups))
        self.assertTrue(all(r["rating_deviation_rd"] > 0 for r in res["glicko2_personal"]))

    # --- PILIER 3 : GRAPHES (#11 - #15) ---
    def test_11_counter_graph_and_exports(self) -> None:
        self.assertEqual(self.graph["node_count"], 40)
        self.assertGreater(self.graph["edge_count"], 100)
        self.assertIn("digraph LoLCounterNetwork", export_graph_dot(self.graph))
        self.assertIn("<graphml", export_graph_graphml(self.graph))

    def test_12_pagerank_and_eigenvector(self) -> None:
        pr = compute_pagerank_dominance(self.graph)
        total_pr = sum(r["pagerank_dominance"] for r in pr)
        self.assertAlmostEqual(total_pr, 1.0, places=2)

    def test_13_rock_paper_scissors_cycles(self) -> None:
        res = detect_rock_paper_scissors_cycles(self.graph)
        self.assertIn("total_3_cycles", res)
        for cyc in res["top_cycles"]:
            self.assertEqual(cyc["cycle"][0], cyc["cycle"][-1])

    def test_14_meta_communities_and_modularity(self) -> None:
        res = detect_meta_communities(self.graph)
        self.assertGreaterEqual(res["community_count"], 1)
        self.assertTrue(-0.5 <= res["modularity_q"] <= 1.0)

    def test_15_shortest_counter_chain_and_betweenness(self) -> None:
        sp = shortest_counter_chain(self.graph, "Tahm Kench", "Garen")
        self.assertTrue(sp["found"])
        self.assertEqual(sp["path"][0], "Tahm Kench")
        self.assertEqual(sp["path"][-1], "Garen")
        btw = compute_betweenness_centrality(self.graph, top_n=5)
        self.assertEqual(len(btw), 5)

    # --- PILIER 4 : BAYÉSIEN, MONTE CARLO & CAUSAL (#16 - #20) ---
    def test_16_bayesian_empirical_shrinkage(self) -> None:
        res = bayesian_winrate_shrinkage(self.history)
        self.assertGreater(len(res["champions"]), 0)
        for c in res["champions"]:
            self.assertLessEqual(c["ci_95_low"], c["bayesian_winrate"])
            self.assertLessEqual(c["bayesian_winrate"], c["ci_95_high"])

    def test_17_monte_carlo_ranked_climbing(self) -> None:
        res = simulate_ranked_climb_monte_carlo(n_games=120, n_simulations=500)
        otp = res["strategies"]["OTP_Blind_Pick"]["prob_reach_target_pct"]
        suite = res["strategies"]["Full_Counterpick_Suite"]["prob_reach_target_pct"]
        self.assertGreater(suite, otp)

    def test_18_sequential_ab_sprt(self) -> None:
        res = sequential_ab_test_sprt(self.history)
        self.assertIn(
            res["decision"],
            {"ACCEPT_H1_VARIANT_BETTER", "ACCEPT_H0_NO_UPLIFT", "CONTINUE_TESTING"},
        )
        self.assertGreater(res["bayes_factor_bf10"], 0.0)

    def test_19_causal_inference_ate(self) -> None:
        res = causal_counterpick_effect(self.history)
        self.assertGreater(len(res["strata"]), 0)
        self.assertGreater(res["causal_ate_counterpick"], 0.0)

    def test_20_tilt_markov_and_runs_test(self) -> None:
        res = analyze_tilt_and_markov(self.history)
        self.assertEqual(res["n_games"], len(self.history))
        self.assertTrue(0.0 <= res["markov_p_win_after_win"] <= 1.0)
        self.assertIsInstance(res["tilt_alert"], bool)

    # --- PILIER 5 : NLP, EXPLAINABILITY & GAMING (#21 - #25) ---
    def test_21_fuzzy_levenshtein(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        res = fuzzy_resolve_champion("mordkaiser", self.opponents)
        self.assertEqual(res["resolved"], "Mordekaiser")
        res2 = fuzzy_resolve_champion("tham kench", self.opponents)
        self.assertEqual(res2["resolved"], "Tahm Kench")

    def test_22_patch_notes_nlp_parser(self) -> None:
        res = parse_patch_notes_nlp(self.patch_text)
        self.assertGreaterEqual(res["champions_analyzed"], 10)
        # Darius est buffé (AD+, heal+, cooldown réduit -> buff), Jax est nerfé (cooldown augmenté -> nerf)
        self.assertEqual(res["impacts"]["Darius"]["verdict"], "BUFF")
        self.assertEqual(res["impacts"]["Jax"]["verdict"], "NERF")

    def test_23_teamcomp_synergy_shannon_entropy(self) -> None:
        # Face à une compo Full AD (n'importe quels champions du catalogue complet 169),
        # Malphite (AP/Tank) doit avoir une meilleure entropie & synergie que Garen (AD)
        allies_ad = ["Kha'Zix", "Talon", "Draven", "Pyke"]
        syn_malph = evaluate_teamcomp_synergy("Malphite", allies_ad, self.profiles)
        syn_garen = evaluate_teamcomp_synergy("Garen", allies_ad, self.profiles)
        self.assertGreater(syn_malph["synergy_score"], syn_garen["synergy_score"])
        self.assertTrue(len(syn_garen["warnings"]) > 0)

    def test_24_shap_additive_exactness(self) -> None:
        p_imp = parse_patch_notes_nlp(self.patch_text)["impacts"]
        res = explain_recommendation_shap("Darius", self.matchups, self.profiles, self.history, patch_impacts=p_imp)
        for rec in res["recommendations"]:
            reconstructed = rec["base_value"] + sum(rec["shap_contributions"].values())
            self.assertAlmostEqual(reconstructed, rec["composite_score"], places=1)

    def test_25_scouting_report_nlg(self) -> None:
        rep = generate_scouting_report("Tahm Kench", "Darius", self.matchups, self.profiles)
        self.assertIn("SCOUTING REPORT", rep["formatted_report"])
        self.assertTrue(len(rep["recommended_counter_item"]) > 0)

    # --- PILIER 6 : ENGINEERING, API & DASHBOARD (#26 - #30) ---
    def test_26_riot_client_and_token_bucket(self) -> None:
        limiter = TokenBucketRateLimiter(capacity=2, refill_per_sec=0.0)
        self.assertTrue(limiter.acquire())
        self.assertTrue(limiter.acquire())
        self.assertFalse(limiter.acquire())
        client = RiotDataDragonClient(offline_mode=True)
        res = client.fetch_champion_catalog()
        self.assertEqual(res["source"], "offline_fallback")
        self.assertEqual(res["champion_count"], 40)

    def test_27_sqlite_match_history_store(self) -> None:
        store = MatchHistoryStore(":memory:")
        count = store.seed_from_json(self.history)
        self.assertEqual(count, 120)
        new_id = store.log_match("Garen", "Jax", True, matchup_score=5, cs_at_10=78.0)
        self.assertEqual(new_id, 121)
        kpis = store.champion_kpi_summary()
        self.assertEqual(len(kpis), len(self.matchups))
        store.close()

    def test_28_meta_drift_jsd_psi(self) -> None:
        res = compute_meta_drift(self.profiles)
        self.assertTrue(0.0 <= res["jensen_shannon_divergence"] <= 1.0)
        self.assertGreaterEqual(res["population_stability_index_psi"], 0.0)
        self.assertGreater(len(res["pool_alerts"]), 0)

    def test_29_rest_api_dispatcher_and_openapi(self) -> None:
        api = DraftAPIService()
        code, health = api.dispatch("/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code_rec, rec = api.dispatch("/recommend?opponent=mordkaiser")
        self.assertEqual(code_rec, 200)
        self.assertEqual(rec["opponent"], "Mordekaiser")

        code_spec, spec = api.dispatch("/openapi.json")
        self.assertEqual(code_spec, 200)
        self.assertIn("/recommend", spec["paths"])

    def test_30_interactive_dashboard_generation(self) -> None:
        bundle = compute_full_analytics_bundle()
        self.assertGreaterEqual(bundle["meta"]["total_roster"], 165)
        self.assertEqual(set(bundle["role_roster"]["by_role"].keys()), {"TOP", "JUNGLE", "MID", "ADC", "SUPPORT"})
        html = build_dashboard_html(bundle, embed_theme_vars=True)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("champ-grid", html)
        self.assertIn("draft-slots", html)
        self.assertIn("counter-svg", html)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dash.html"
            p.write_text(html, encoding="utf-8")
            self.assertGreater(p.stat().st_size, 25000)

    def test_31_sync_riot_key_loader_and_sanitization(self) -> None:
        import sync_riot

        with tempfile.TemporaryDirectory() as tmp:
            env_txt = Path(tmp) / ".env-riotkeys.txt"
            env_txt.write_text("RIOT_API_KEY=TEST-PLACEHOLDER-KEY\n", encoding="utf-8")
            self.assertEqual(sync_riot.load_riot_api_key(env_txt), "TEST-PLACEHOLDER-KEY")

        rec = sync_riot.sanitize_match_record(
            1, "16.23", "Garen", "Darius", 1, 0.85, True, 72.4, 8, 3, 5, 29.5, 1522
        )
        self.assertNotIn("puuid", rec)
        self.assertNotIn("riot_id", rec)
        self.assertEqual(rec["champion"], "Garen")


if __name__ == "__main__":
    unittest.main()
