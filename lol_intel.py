#!/usr/bin/env python3
"""Master CLI — LoL Top Lane Draft Intelligence & Analytics Suite (30 Briques).

Exécute les 30 modules Data Science / ML / Théorie des Jeux / Graphes / Bayésien /
Causal / NLP / Engineering / REST API / Dashboard HTML en Python 3 pur (zéro dépendance).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from lol_intel.api_server import DraftAPIService, run_http_server  # noqa: E402
from lol_intel.dashboard_builder import compute_full_analytics_bundle, export_dashboard  # noqa: E402
from lol_intel.data_loader import (  # noqa: E402
    list_all_opponents,
    load_match_history,
    load_matchups,
    load_patch_notes,
    load_profiles,
)
from lol_intel.engineering import MatchHistoryStore, RiotDataDragonClient, compute_meta_drift  # noqa: E402
from lol_intel.game_theory import (  # noqa: E402
    compute_nash_equilibrium,
    optimize_blind_pick,
    optimize_champion_pool,
    recommend_optimal_bans,
    solve_draft_alpha_beta,
)
from lol_intel.graph_analytics import (  # noqa: E402
    build_counter_graph,
    compute_betweenness_centrality,
    compute_pagerank_dominance,
    detect_meta_communities,
    detect_rock_paper_scissors_cycles,
    export_graph_dot,
    shortest_counter_chain,
)
from lol_intel.nlp_explain import (  # noqa: E402
    evaluate_teamcomp_synergy,
    explain_recommendation_shap,
    fuzzy_resolve_champion,
    generate_scouting_report,
    parse_patch_notes_nlp,
)
from lol_intel.recommender import (  # noqa: E402
    collaborative_champion_similarity,
    compute_bradley_terry_and_glicko2,
    content_based_recommend,
    contextual_bandit_pick,
    train_matrix_factorization,
)
from lol_intel.statistics_causal import (  # noqa: E402
    analyze_tilt_and_markov,
    bayesian_winrate_shrinkage,
    causal_counterpick_effect,
    sequential_ab_test_sprt,
    simulate_ranked_climb_monte_carlo,
)


def run_demo_all(output_dashboard: Path | None = None) -> None:
    """Démontre de bout en bout les 30 briques techniques sur les données du dépôt."""
    matchups = load_matchups()
    profiles = load_profiles()
    patch_text = load_patch_notes()
    history = load_match_history()
    opponents = list_all_opponents(matchups)

    print("=" * 78)
    print("  LOL TOP LANE DRAFT INTELLIGENCE SUITE — DÉMO COMPLÈTE DES 30 BRIQUES")
    print("=" * 78)

    # --- PILIER 1 ---
    print("\n[PILIER 1] THÉORIE DES JEUX & OPTIMISATION COMBINATOIRE (#1 à #5)")
    nash = compute_nash_equilibrium(matchups)
    print(f"  #1 Nash Equilibrium     : support={nash['support']} | val={nash['game_value']} | gap={nash['exploitability_gap']}")
    blind = optimize_blind_pick(matchups, profiles)
    print(f"  #2 Blind Pick Optimal   : #1 {blind[0]['champion']} (index={blind[0]['blind_pick_index']}, min={blind[0]['wald_min']}/5, risque={blind[0]['hard_matchup_risk']*100:.1f}%)")
    pool3 = optimize_champion_pool(matchups, profiles, pool_size=3)
    print(f"  #3 Pool Minimal (k=3)   : {pool3['optimal_pool']} -> couverture méta {pool3['meta_coverage_pct']}% ({pool3['opponents_countered']}/{pool3['total_opponents']})")
    bans = recommend_optimal_bans(matchups, profiles, top_n=3)
    print(f"  #4 Bans Optimaux (EUG)  : " + ", ".join(f"{b['ban_target']} (+{b['expected_wr_gain_pct']}%)" for b in bans))
    ab = solve_draft_alpha_beta(matchups, profiles, bans_per_side=1)
    seq_txt = " -> ".join(f"{s['side']}:{s['action']}({s['champion']})" for s in ab["optimal_sequence"])
    print(f"  #5 Draft Alpha-Beta     : {seq_txt} (prunes={ab['alpha_beta_prunes']})")

    # --- PILIER 2 ---
    print("\n[PILIER 2] SYSTÈMES DE RECOMMANDATION & PRÉFÉRENCES (#6 à #10)")
    als = train_matrix_factorization(matchups)
    top_imp = als["missing_predictions"][0]
    print(f"  #6 Matrix Fact. (ALS)   : RMSE={als['train_rmse']} | {als['missing_entries_predicted']} manquants imputés (ex. {top_imp['champion']} vs {top_imp['opponent']} = {top_imp['predicted_score']}/5)")
    collab = collaborative_champion_similarity("Garen", matchups)
    print(f"  #7 Collab Filtering     : Garen jumeau={collab['most_similar_twin']['champion']} (r={collab['most_similar_twin']['pearson_corr']}), complémentaire={collab['most_complementary_partner']['champion']} (r={collab['most_complementary_partner']['pearson_corr']})")
    cb = content_based_recommend("Aatrox", profiles, matchups)
    print(f"  #8 Content-Based+ColdSt : Aatrox ~ {[x['champion'] for x in cb['similar_champions'][:3]]} | Cold-Start: {cb['cold_start_matchup_estimates']}")
    bandit = contextual_bandit_pick("Darius", matchups, history)
    print(f"  #9 Bandits Contextuels  : vs Darius -> Thompson={bandit['thompson_recommended']} | UCB1={bandit['ucb1_recommended']}")
    bt_g = compute_bradley_terry_and_glicko2(matchups, history)
    print(f" #10 Bradley-Terry/Glicko : BT #1={bt_g['bradley_terry_pool'][0]['champion']} (Elo {bt_g['bradley_terry_pool'][0]['elo_equivalent']}) | Glicko-2 #1={bt_g['glicko2_personal'][0]['champion']} ({bt_g['glicko2_personal'][0]['glicko2_rating']}±{bt_g['glicko2_personal'][0]['rating_deviation_rd']})")

    # --- PILIER 3 ---
    print("\n[PILIER 3] GRAPHES & ANALYSE DE RÉSEAUX DE MATCH-UPS (#11 à #15)")
    graph = build_counter_graph(matchups, min_score=4)
    dot_lines = len(export_graph_dot(graph).splitlines())
    print(f" #11 Counter Network      : {graph['node_count']} nœuds, {graph['edge_count']} arêtes orientées (export DOT: {dot_lines} lignes)")
    pr = compute_pagerank_dominance(graph)
    print(f" #12 PageRank Dominance   : Top 3 = " + ", ".join(f"{r['champion']} ({r['pagerank_dominance']})" for r in pr[:3]))
    rps = detect_rock_paper_scissors_cycles(graph)
    first_cyc = " -> ".join(rps["top_cycles"][0]["cycle"]) if rps["top_cycles"] else "Aucun"
    print(f" #13 Cycles RPS Intrans.  : {rps['total_3_cycles']} triangles (ex. {first_cyc})")
    comm = detect_meta_communities(graph)
    print(f" #14 Communautés Méta     : {comm['community_count']} clusters | Modularité Q={comm['modularity_q']}")
    sp = shortest_counter_chain(graph, "Tahm Kench", "Garen")
    btw = compute_betweenness_centrality(graph, top_n=3)
    print(f" #15 Dijkstra & Brandes   : Chaîne Tahm Kench -> Garen = {sp['path']} | Top Pivot={btw[0]['champion']} ({btw[0]['betweenness']})")

    # --- PILIER 4 ---
    print("\n[PILIER 4] INFÉRENCE BAYÉSIENNE, MONTE CARLO & CAUSAL (#16 à #20)")
    bayes = bayesian_winrate_shrinkage(history)
    b0 = bayes["champions"][0]
    print(f" #16 Bayesian Shrinkage   : #1 {b0['champion']} WR brut={b0['raw_winrate']*100:.1f}% -> bayésien={b0['bayesian_winrate']*100:.1f}% IC95=[{b0['ci_95_low']*100:.1f}%, {b0['ci_95_high']*100:.1f}%]")
    mc = simulate_ranked_climb_monte_carlo(n_games=150, n_simulations=1500)
    print(f" #17 Monte Carlo Ranked   : P(+400 LP) OTP={mc['strategies']['OTP_Blind_Pick']['prob_reach_target_pct']}% vs Suite={mc['strategies']['Full_Counterpick_Suite']['prob_reach_target_pct']}%")
    sprt = sequential_ab_test_sprt(history)
    print(f" #18 Test A/B Wald SPRT   : LLR={sprt['log_likelihood_ratio']} | BF10={sprt['bayes_factor_bf10']} | Décision={sprt['decision']}")
    causal = causal_counterpick_effect(history)
    print(f" #19 Inférence Causale    : Naïf={causal['naive_difference']*100:+.2f}% | ATE Causal={causal['causal_ate_counterpick']*100:+.2f}% | Biais={causal['estimated_confounding_bias']*100:+.2f}%")
    tilt = analyze_tilt_and_markov(history)
    print(f" #20 Markov & Tilt Runs   : P(W|W)={tilt['markov_p_win_after_win']*100:.1f}% vs P(W|LL)={tilt['markov_p_win_after_2_losses']*100:.1f}% | Z_runs={tilt['wald_wolfowitz_z']} | Alert={tilt['tilt_alert']}")

    # --- PILIER 5 ---
    print("\n[PILIER 5] NLP, EXPLAINABILITY & FEATURE ENGINEERING (#21 à #25)")
    fz = fuzzy_resolve_champion("mordkaiser", opponents)
    print(f" #21 Fuzzy Levenshtein    : 'mordkaiser' -> '{fz['resolved']}' (conf={fz['confidence']}, dist={fz['edit_distance']})")
    pnlp = parse_patch_notes_nlp(patch_text)
    print(f" #22 Patch Notes NLP      : {pnlp['champions_analyzed']} champions | Top Buff={pnlp['ranked_impacts'][0]['champion']} ({pnlp['ranked_impacts'][0]['score']:+.2f}) | Top Nerf={pnlp['ranked_impacts'][-1]['champion']} ({pnlp['ranked_impacts'][-1]['score']:+.2f})")
    syn = evaluate_teamcomp_synergy("Malphite", ["Lee Sin", "Yasuo", "Jinx", "Lulu"], profiles)
    print(f" #23 Synergie 5v5 Entropy : Malphite + compo AD -> H_shannon={syn['damage_shannon_entropy']} | Score={syn['synergy_score']} | Mix={syn['damage_mix']}")
    shap = explain_recommendation_shap("Darius", matchups, profiles, history, patch_impacts=pnlp["impacts"])
    s0 = shap["recommendations"][0]
    print(f" #24 Explication SHAP     : vs Darius -> #1 {s0['champion']} (score={s0['composite_score']}) {s0['shap_contributions']}")
    scout = generate_scouting_report(s0["champion"], "Darius", matchups, profiles)
    print(f" #25 Scouting Report NLG  : {scout['champion']} vs Darius -> Item clé: {scout['recommended_counter_item']} | Delta E/M/L={scout['phase_deltas']}")

    # --- PILIER 6 ---
    print("\n[PILIER 6] DATA ENGINEERING, REST API & DASHBOARD (#26 à #30)")
    riot = RiotDataDragonClient(offline_mode=True).fetch_champion_catalog()
    print(f" #26 Riot API TokenBucket : source={riot['source']} | patch={riot['patch']} | champs={riot['champion_count']}")
    store = MatchHistoryStore(":memory:")
    n_seeded = store.seed_from_json(history)
    store.log_match("Malphite", "Jax", True, matchup_score=4, cs_at_10=74.5, kda="4/1/11")
    top_sql = store.champion_kpi_summary()[0]
    store.close()
    print(f" #27 SQLite Match Store   : {n_seeded + 1} parties stockées | Top KPI: {top_sql['champion']} ({top_sql['winrate_pct']}% WR, net {top_sql['net_lp']:+d} LP)")
    drift = compute_meta_drift(profiles)
    print(f" #28 Meta Drift JSD/PSI   : {drift['patch_transition']} | JSD={drift['jensen_shannon_divergence']} | PSI={drift['population_stability_index_psi']} | Alertes={len(drift['pool_alerts'])}")
    api = DraftAPIService()
    st_code, health = api.dispatch("/health")
    print(f" #29 REST API + OpenAPI   : GET /health -> HTTP {st_code} ({len(api.openapi_spec()['paths'])} endpoints)")
    dash_path = output_dashboard or (ROOT_DIR / "reports" / "lol_draft_dashboard.html")
    export_dashboard(dash_path, embed_theme_vars=True)
    print(f" #30 Dashboard Interactif : généré -> {dash_path} ({dash_path.stat().st_size:,} octets)")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LoL Top Lane Draft Intelligence Suite — 30 Briques Data & ML."
    )
    parser.add_argument("--demo-all", action="store_true", help="Exécuter la démo complète des 30 briques.")
    sub = parser.add_subparsers(dest="command")

    p_rec = sub.add_parser("recommend", help="Recommandation SHAP + Fuzzy + Synergie 5v5.")
    p_rec.add_argument("opponent", help="Champion adverse (tolérant aux fautes).")
    p_rec.add_argument("--allies", default="Lee Sin,Yasuo,Jinx,Lulu", help="Alliés séparés par virgule.")

    sub.add_parser("gametheory", help="Nash, Blind-Pick, Pool optimal, Bans & Alpha-Beta.")
    sub.add_parser("recsys", help="ALS Matrix Factorization, Collaborative, Content-Based, Bandits & Glicko-2.")
    sub.add_parser("graph", help="Counter Graph, PageRank, Cycles RPS, Communautés & Brandes.")
    sub.add_parser("stats", help="Bayésien, Monte Carlo, SPRT, Causal ATE & Markov Tilt.")
    sub.add_parser("patch", help="Analyseur NLP Patch Notes & Meta Drift JSD/PSI.")

    p_dash = sub.add_parser("dashboard", help="Générer le dashboard HTML autonome.")
    p_dash.add_argument("--out", type=Path, default=ROOT_DIR / "reports" / "lol_draft_dashboard.html")

    p_srv = sub.add_parser("serve", help="Démarrer l'API REST HTTP JSON.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.demo_all or not args.command:
        run_demo_all()
        return

    matchups = load_matchups()
    profiles = load_profiles()
    history = load_match_history()

    if args.command == "recommend":
        opps = list_all_opponents(matchups)
        fz = fuzzy_resolve_champion(args.opponent, opps)
        if not fz["resolved"]:
            print(f"Introuvable. Suggestions : {fz['suggestions']}")
            return
        allies = [a.strip() for a in args.allies.split(",") if a.strip()]
        p_imp = parse_patch_notes_nlp(load_patch_notes())["impacts"]
        res = explain_recommendation_shap(fz["resolved"], matchups, profiles, history, allies, p_imp)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "gametheory":
        out = {
            "nash": compute_nash_equilibrium(matchups),
            "blind_picks": optimize_blind_pick(matchups, profiles),
            "optimal_pool": optimize_champion_pool(matchups, profiles, pool_size=3),
            "optimal_bans": recommend_optimal_bans(matchups, profiles),
            "alpha_beta": solve_draft_alpha_beta(matchups, profiles),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "recsys":
        out = {
            "als": train_matrix_factorization(matchups),
            "collab_garen": collaborative_champion_similarity("Garen", matchups),
            "content_aatrox": content_based_recommend("Aatrox", profiles, matchups),
            "bandit_darius": contextual_bandit_pick("Darius", matchups, history),
            "ratings": compute_bradley_terry_and_glicko2(matchups, history),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "graph":
        g = build_counter_graph(matchups)
        out = {
            "summary": {"nodes": g["node_count"], "edges": g["edge_count"]},
            "pagerank": compute_pagerank_dominance(g)[:10],
            "rps_cycles": detect_rock_paper_scissors_cycles(g),
            "communities": detect_meta_communities(g),
            "betweenness": compute_betweenness_centrality(g),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "stats":
        out = {
            "bayesian": bayesian_winrate_shrinkage(history),
            "monte_carlo": simulate_ranked_climb_monte_carlo(),
            "sprt": sequential_ab_test_sprt(history),
            "causal": causal_counterpick_effect(history),
            "tilt": analyze_tilt_and_markov(history),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "patch":
        out = {
            "patch_nlp": parse_patch_notes_nlp(load_patch_notes()),
            "meta_drift": compute_meta_drift(profiles),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "dashboard":
        p = export_dashboard(args.out, embed_theme_vars=True)
        print(f"Dashboard généré : {p}")
    elif args.command == "serve":
        run_http_server(args.host, args.port)


if __name__ == "__main__":
    main()
