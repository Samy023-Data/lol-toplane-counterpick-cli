"""Pilier 6 (Partie C) — Générateur de Dashboard Interactif HTML/JS/SVG (Feature #30).

Agrège les résultats des 29 modules analytiques et le catalogue complet de 169 champions
classés par rôle (TOP, JUNGLE, MID, ADC, SUPPORT) dans un fichier HTML autonome
avec sélecteur visuel par carrés façon Champ Select.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data_loader import (
    list_all_opponents,
    load_match_history,
    load_matchups,
    load_patch_notes,
    load_profiles,
    load_role_roster,
)
from .engineering import MatchHistoryStore, RiotDataDragonClient, compute_meta_drift
from .game_theory import (
    compute_nash_equilibrium,
    optimize_blind_pick,
    optimize_champion_pool,
    recommend_optimal_bans,
    solve_draft_alpha_beta,
)
from .graph_analytics import (
    build_counter_graph,
    compute_betweenness_centrality,
    compute_pagerank_dominance,
    detect_meta_communities,
    detect_rock_paper_scissors_cycles,
    shortest_counter_chain,
)
from .nlp_explain import (
    explain_recommendation_shap,
    generate_scouting_report,
    parse_patch_notes_nlp,
)
from .recommender import (
    collaborative_champion_similarity,
    compute_bradley_terry_and_glicko2,
    content_based_recommend,
    contextual_bandit_pick,
    train_matrix_factorization,
)
from .statistics_causal import (
    analyze_tilt_and_markov,
    bayesian_winrate_shrinkage,
    causal_counterpick_effect,
    sequential_ab_test_sprt,
    simulate_ranked_climb_monte_carlo,
)


def compute_full_analytics_bundle() -> dict[str, Any]:
    """Exécute l'ensemble des 29 briques analytiques et retourne un bundle JSON complet."""
    matchups = load_matchups()
    profiles = load_profiles()
    role_roster = load_role_roster()
    patch_text = load_patch_notes()
    history = load_match_history()

    store = MatchHistoryStore(":memory:")
    store.seed_from_json(history)
    sql_kpis = store.champion_kpi_summary()
    store.close()

    patch_nlp = parse_patch_notes_nlp(patch_text)
    graph = build_counter_graph(matchups, min_score=4)
    als = train_matrix_factorization(matchups)
    bt_glicko = compute_bradley_terry_and_glicko2(matchups, history)
    riot_client = RiotDataDragonClient(offline_mode=True)

    imputed_lookup: dict[str, dict[str, float]] = {}
    for pred in als["missing_predictions"]:
        imputed_lookup.setdefault(pred["champion"], {})[pred["opponent"]] = pred["predicted_score"]

    default_allies = {"JUNGLE": "Lee Sin", "MID": "Yasuo", "ADC": "Jinx", "SUPPORT": "Lulu"}
    opponents = list_all_opponents(matchups)

    bundle = {
        "meta": {
            "pool": sorted(matchups.keys()),
            "opponents": opponents,
            "default_allies": default_allies,
            "total_features": 30,
            "total_roster": role_roster["meta"]["total_champions"],
            "role_counts": role_roster["meta"]["role_counts"],
        },
        "role_roster": role_roster,
        "raw_matchups": matchups,
        "profiles": profiles,
        "imputed_lookup": imputed_lookup,
        "pillar1_game_theory": {
            "nash": compute_nash_equilibrium(matchups, iterations=2000),
            "blind_picks": optimize_blind_pick(matchups, profiles),
            "optimal_pool_3": optimize_champion_pool(matchups, profiles, pool_size=3),
            "optimal_bans": recommend_optimal_bans(matchups, profiles, top_n=8),
            "alpha_beta_draft": solve_draft_alpha_beta(matchups, profiles, bans_per_side=1),
        },
        "pillar2_recommender": {
            "matrix_factorization": als,
            "collab_garen": collaborative_champion_similarity("Garen", matchups),
            "content_aatrox": content_based_recommend("Aatrox", profiles, matchups),
            "bandit_darius": contextual_bandit_pick("Darius", matchups, history),
            "bradley_terry": bt_glicko["bradley_terry_pool"],
            "glicko2": bt_glicko["glicko2_personal"],
        },
        "pillar3_graph": {
            "summary": {"nodes": graph["node_count"], "edges": graph["edge_count"]},
            "pool_edges": [
                e for e in graph["edges"]
                if e["source"] in matchups and e["target"] in matchups
            ],
            "pagerank": compute_pagerank_dominance(graph)[:12],
            "rps_cycles": detect_rock_paper_scissors_cycles(graph, max_cycles=10),
            "communities": detect_meta_communities(graph),
            "shortest_path_example": shortest_counter_chain(graph, "Tahm Kench", "Garen"),
            "betweenness": compute_betweenness_centrality(graph, top_n=10),
        },
        "pillar4_stats_causal": {
            "bayesian": bayesian_winrate_shrinkage(history),
            "monte_carlo": simulate_ranked_climb_monte_carlo(n_games=150, n_simulations=1500),
            "sprt": sequential_ab_test_sprt(history),
            "causal": causal_counterpick_effect(history),
            "tilt": analyze_tilt_and_markov(history),
        },
        "pillar5_nlp_explain": {
            "patch_nlp": patch_nlp,
            "shap_example_darius": explain_recommendation_shap(
                "Darius", matchups, profiles, history, list(default_allies.values()), patch_nlp["impacts"]
            ),
            "scouting_example": generate_scouting_report("Tahm Kench", "Darius", matchups, profiles),
        },
        "pillar6_engineering": {
            "riot_client_status": riot_client.fetch_champion_catalog(),
            "sqlite_kpis": sql_kpis,
            "meta_drift": compute_meta_drift(profiles),
        },
    }
    return bundle


STANDALONE_THEME_CSS = """
  <style>
    :root {
      --background: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --card-border: #1f2937;
      --foreground: #f3f4f6;
      --muted-foreground: #9ca3af;
      --primary: #38bdf8;
      --primary-foreground: #0b1120;
      --success: #22c55e;
      --warning: #f59e0b;
      --error: #ef4444;
      --accent: #818cf8;
    }
  </style>
"""


def build_dashboard_html(
    bundle: dict[str, Any] | None = None,
    embed_theme_vars: bool = True,
) -> str:
    """Construit le code HTML complet du dashboard interactif avec sélecteur Champ Select par carrés."""
    data = bundle if bundle is not None else compute_full_analytics_bundle()
    payload_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    theme_block = STANDALONE_THEME_CSS if embed_theme_vars else ""

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LoL Top Lane Draft Intelligence — 30 Briques &amp; 169 Champions</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  {theme_block}
  <style>
    .tab-active {{
      border-bottom: 2px solid var(--primary);
      color: var(--primary);
      font-weight: 600;
    }}
    .slot-active {{
      border-color: var(--primary) !important;
      box-shadow: 0 0 0 2px color-mix(in srgb, var(--primary) 35%, transparent);
    }}
    .slot-enemy-active {{
      border-color: var(--error) !important;
      box-shadow: 0 0 0 2px color-mix(in srgb, var(--error) 35%, transparent);
    }}
    .champ-square {{
      transition: transform 0.1s ease, border-color 0.1s ease;
    }}
    .champ-square:hover {{
      transform: translateY(-2px);
      border-color: var(--primary);
    }}
    .heat-cell {{
      min-width: 28px;
      height: 26px;
      font-size: 12px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 4px;
      font-weight: 600;
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased min-h-screen">
  <div class="max-w-7xl mx-auto px-4 py-5 space-y-5 min-w-0">
    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2 text-xs uppercase tracking-wider text-[var(--primary)] font-semibold">
          <span>League of Legends Top Lane</span>
          <span>•</span>
          <span>169 Champions par Rôle</span>
          <span>•</span>
          <span>30 Briques Data &amp; ML</span>
        </div>
        <h1 class="text-2xl font-bold mt-1">Draft Intelligence &amp; Counter-Pick Suite</h1>
        <p class="text-xs text-[var(--muted-foreground)] mt-1">
          Sélecteur visuel par carrés (Top / Jungle / Mid / ADC / Support), décomposition SHAP, Entropie 5v5, Théorie des Jeux, ALS, Graphes, Bayésien, Causal &amp; NLP.
        </p>
      </div>
      <div class="grid grid-cols-3 gap-2 text-center shrink-0">
        <div class="px-3 py-2 rounded-lg border border-[var(--border)]">
          <div class="text-lg font-bold text-[var(--primary)]" id="kpi-roster">169</div>
          <div class="text-xs text-[var(--muted-foreground)]">Champions</div>
        </div>
        <div class="px-3 py-2 rounded-lg border border-[var(--border)]">
          <div class="text-lg font-bold text-[var(--success)]">5</div>
          <div class="text-xs text-[var(--muted-foreground)]">Rôles</div>
        </div>
        <div class="px-3 py-2 rounded-lg border border-[var(--border)]">
          <div class="text-lg font-bold text-[var(--accent)]">30</div>
          <div class="text-xs text-[var(--muted-foreground)]">Modules</div>
        </div>
      </div>
    </header>

    <!-- Navigation Tabs -->
    <nav class="flex overflow-x-auto whitespace-nowrap gap-5 border-b border-[var(--border)] text-sm pb-1">
      <button class="pb-2 tab-btn tab-active" data-tab="draft">1. Champ Select &amp; SHAP</button>
      <button class="pb-2 tab-btn text-[var(--muted-foreground)]" data-tab="gametheory">2. Théorie des Jeux</button>
      <button class="pb-2 tab-btn text-[var(--muted-foreground)]" data-tab="matrix">3. Heatmap &amp; ALS / RecSys</button>
      <button class="pb-2 tab-btn text-[var(--muted-foreground)]" data-tab="graph">4. Graphe &amp; PageRank</button>
      <button class="pb-2 tab-btn text-[var(--muted-foreground)]" data-tab="stats">5. Bayésien, Causal &amp; MC</button>
      <button class="pb-2 tab-btn text-[var(--muted-foreground)]" data-tab="nlp">6. Patch NLP &amp; Sources</button>
    </nav>

    <!-- TAB 1: CHAMP SELECT PAR CARRÉS + SHAP -->
    <section id="tab-draft" class="tab-panel space-y-4">
      <!-- 5 Draft Role Slots -->
      <div class="grid grid-cols-2 sm:grid-cols-5 gap-2.5" id="draft-slots"></div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <!-- Left: Clickable Champion Squares Grid -->
        <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="font-semibold text-sm" id="grid-title">Choisir : Ennemi TOP</h2>
              <p class="text-xs text-[var(--muted-foreground)]" id="grid-sub">Clique sur un carré pour l'assigner au slot actif.</p>
            </div>
            <div class="flex flex-wrap gap-1.5 text-xs" id="role-filter-pills"></div>
          </div>

          <div class="flex flex-wrap gap-2 items-center">
            <input id="grid-search" type="text" placeholder="Rechercher un champion (tolérant aux fautes : mordkaiser, kai, lee...)"
              class="flex-1 min-w-[200px] px-3 py-2 text-xs rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]" />
            <span class="text-xs text-[var(--muted-foreground)] font-mono" id="grid-count"></span>
          </div>

          <div class="flex flex-wrap gap-3 text-xs text-[var(--muted-foreground)]">
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-sm bg-amber-500"></span>AD</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-sm bg-sky-400"></span>AP</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-sm bg-violet-400"></span>Hybride / True</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2 h-2 rounded-full bg-emerald-400"></span>Match-up exact (Top)</span>
          </div>

          <!-- Square Grid -->
          <div id="champ-grid" class="grid grid-cols-3 sm:grid-cols-5 md:grid-cols-6 gap-2 max-h-[430px] overflow-y-auto pr-1"></div>
        </div>

        <!-- Right: SHAP Recommendations + 5v5 Entropy + Scouting -->
        <div class="lg:col-span-5 space-y-4">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-1">
              <h2 class="font-semibold text-sm">Top Counter-Picks (SHAP)</h2>
              <span class="text-xs text-[var(--muted-foreground)]" id="shap-vs-label">vs Darius</span>
            </div>
            <div id="shap-cards" class="space-y-2.5"></div>
          </div>

          <div id="scouting-box" class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 text-xs space-y-1.5"></div>

          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 text-xs text-[var(--muted-foreground)] space-y-1">
            <div class="font-semibold text-[var(--foreground)]">Origine des données affichées</div>
            <div>• <b>Scores Lane (1–5)</b> : base fixe personnelle (<code>data/matchups.json</code>, 40 Top Laners) + imputation ALS / Cold-Start.</div>
            <div>• <b>Nb de parties &amp; Maîtrises</b> : historique local de démo (<code>data/sample_match_history.json</code>, 120 parties), remplaçable par tes vraies games via <b>Riot API (match-v5 / mastery-v4)</b> ou SQLite local.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: GAME THEORY -->
    <section id="tab-gametheory" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Équilibre de Nash (Stratégies Mixtes Zero-Sum)</h2>
          <p class="text-xs text-[var(--muted-foreground)]" id="nash-meta"></p>
          <div id="nash-bars" class="space-y-2"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Solveur de Draft Alpha-Beta &amp; Pool Optimal (3 champs)</h2>
          <div id="pool-opt-box" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1"></div>
          <div id="alphabeta-box" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1"></div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 overflow-x-auto">
          <h2 class="font-semibold text-base mb-2">Optimiseur de Blind Pick (Wald / Hurwicz / Regret de Savage)</h2>
          <table class="w-full text-xs text-left">
            <thead class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
              <tr><th class="py-1.5">Champion</th><th>Index</th><th>E[Score]</th><th>Min (Wald)</th><th>Regret Max</th><th>Risque &le;2</th></tr>
            </thead>
            <tbody id="blind-table" class="divide-y divide-[var(--border)]"></tbody>
          </table>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 overflow-x-auto">
          <h2 class="font-semibold text-base mb-2">Bans Optimaux (Counterfactual Expected Utility Gain)</h2>
          <table class="w-full text-xs text-left">
            <thead class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
              <tr><th class="py-1.5">Ban Cible</th><th>Gain WR</th><th>Pick Rate</th><th>Meilleure Réponse</th></tr>
            </thead>
            <tbody id="ban-table" class="divide-y divide-[var(--border)]"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: HEATMAP, ALS & RECSYS -->
    <section id="tab-matrix" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="font-semibold text-base">Heatmap des Match-ups (8 &times; 40) + Imputation ALS</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Les cellules pointillées (*) sont les scores manquants prédits par Factorisation de Matrice (ALS).</p>
          </div>
          <div id="als-badge" class="text-xs font-mono px-2.5 py-1 rounded border border-[var(--border)]"></div>
        </div>
        <div class="overflow-x-auto">
          <table id="heatmap-table" class="text-xs border-collapse"></table>
        </div>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
          <h3 class="font-semibold text-sm">Bradley-Terry (Pool MLE)</h3>
          <div id="bt-list" class="space-y-1.5 text-xs"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
          <h3 class="font-semibold text-sm">Glicko-2 Personnel (Rating &plusmn; RD)</h3>
          <div id="glicko-list" class="space-y-1.5 text-xs"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
          <h3 class="font-semibold text-sm">Bandits Contextuels (vs Darius)</h3>
          <div id="bandit-list" class="space-y-1.5 text-xs"></div>
        </div>
      </div>
    </section>

    <!-- TAB 4: GRAPH & PAGERANK -->
    <section id="tab-graph" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
          <h2 class="font-semibold text-base mb-2">Réseau Orienté des Counters (Sous-graphe du Pool)</h2>
          <p class="text-xs text-[var(--muted-foreground)] mb-2">Flèche A &rarr; B : A domine B (score &ge; 4/5). Épaisseur = intensité.</p>
          <div class="w-full overflow-x-auto flex justify-center">
            <svg id="counter-svg" viewBox="0 0 460 360" class="w-full max-w-md h-auto"></svg>
          </div>
        </div>
        <div class="space-y-4">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
            <h2 class="font-semibold text-base mb-2">PageRank "Meta Dominance" &amp; Betweenness</h2>
            <div id="pagerank-list" class="space-y-1.5 text-xs"></div>
          </div>
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
            <h2 class="font-semibold text-base mb-2">Cycles Intransitifs (Pierre-Feuille-Ciseaux) &amp; Communautés</h2>
            <div id="cycles-box" class="text-xs space-y-1.5"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 5: BAYESIAN, CAUSAL, MONTE CARLO, TILT -->
    <section id="tab-stats" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Simulateur Monte Carlo Ranked (Interactif)</h2>
          <div class="flex flex-wrap gap-4 text-xs">
            <label class="flex items-center gap-2">Winrate:
              <input id="mc-wr" type="range" min="48" max="62" step="0.5" value="55.5" class="accent-[var(--primary)]" />
              <span id="mc-wr-val" class="font-mono font-semibold">55.5%</span>
            </label>
            <label class="flex items-center gap-2">Parties:
              <input id="mc-games" type="range" min="50" max="300" step="10" value="150" class="accent-[var(--primary)]" />
              <span id="mc-games-val" class="font-mono font-semibold">150</span>
            </label>
          </div>
          <div id="mc-live-out" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs"></div>
          <div id="mc-presets" class="space-y-1.5 text-xs"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Inférence Causale (ATE) &amp; Détection de Tilt (Markov)</h2>
          <div id="causal-box" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1"></div>
          <div id="tilt-box" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1"></div>
          <div id="sprt-box" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] text-xs space-y-1"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 overflow-x-auto">
        <h2 class="font-semibold text-base mb-2">Estimation Bayésienne de Winrate (Empirical Bayes Shrinkage &amp; IC 95%)</h2>
        <table class="w-full text-xs text-left">
          <thead class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
            <tr><th class="py-1.5">Champion</th><th>Parties</th><th>WR Brut</th><th>WR Bayésien</th><th>Shrinkage</th><th>IC 95%</th></tr>
          </thead>
          <tbody id="bayes-table" class="divide-y divide-[var(--border)]"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 6: PATCH NLP & DRIFT -->
    <section id="tab-nlp" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Analyseur NLP de Patch Notes (Patch 14.21)</h2>
          <div id="patch-list" class="space-y-2 text-xs"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <h2 class="font-semibold text-base">Drift de Méta Inter-Patchs (JSD &amp; PSI) + Riot API</h2>
          <div id="drift-box" class="space-y-2 text-xs"></div>
        </div>
      </div>
    </section>
  </div>

  <script>
    const DATA = {payload_json};
    const ROSTER = DATA.role_roster.champions;
    const BY_ROLE = DATA.role_roster.by_role;
    document.getElementById('kpi-roster').textContent = DATA.meta.total_roster;

    // --- Tab switching ---
    document.querySelectorAll('.tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.tab-btn').forEach(b => {{
          b.classList.remove('tab-active');
          b.classList.add('text-[var(--muted-foreground)]');
        }});
        btn.classList.add('tab-active');
        btn.classList.remove('text-[var(--muted-foreground)]');
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.add('hidden'));
        document.getElementById('tab-' + btn.dataset.tab).classList.remove('hidden');
      }});
    }});

    // --- Draft state (5 clickable slots) ---
    const SLOTS = [
      {{ id: 'ENEMY_TOP', label: 'Ennemi TOP', icon: '🎯', defaultRole: 'TOP', isEnemy: true }},
      {{ id: 'JUNGLE',    label: 'Allié JUNGLE', icon: '🌲', defaultRole: 'JUNGLE', isEnemy: false }},
      {{ id: 'MID',       label: 'Allié MID', icon: '⚡', defaultRole: 'MID', isEnemy: false }},
      {{ id: 'ADC',       label: 'Allié ADC', icon: '🏹', defaultRole: 'ADC', isEnemy: false }},
      {{ id: 'SUPPORT',   label: 'Allié SUPPORT', icon: '🛡️', defaultRole: 'SUPPORT', isEnemy: false }},
    ];
    const draftState = {{
      ENEMY_TOP: 'Darius',
      JUNGLE: DATA.meta.default_allies.JUNGLE,
      MID: DATA.meta.default_allies.MID,
      ADC: DATA.meta.default_allies.ADC,
      SUPPORT: DATA.meta.default_allies.SUPPORT,
    }};
    let activeSlot = 'ENEMY_TOP';
    let activeRoleFilter = 'TOP';

    function cleanName(s) {{ return s.toLowerCase().replace(/[^a-z0-9]/g, ''); }}
    function lev(a, b) {{
      const dp = Array.from({{length: a.length + 1}}, (_, i) => [i]);
      for (let j = 1; j <= b.length; j++) dp[0][j] = j;
      for (let i = 1; i <= a.length; i++)
        for (let j = 1; j <= b.length; j++)
          dp[i][j] = Math.min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(a[i-1]===b[j-1]?0:1));
      return dp[a.length][b.length];
    }}
    function dmgBadge(info) {{
      if (info.true >= 0.2) return {{ txt: 'TRUE', bar: 'bg-violet-400', col: 'text-violet-300' }};
      if (info.ad >= 0.65) return {{ txt: 'AD', bar: 'bg-amber-500', col: 'text-amber-300' }};
      if (info.ap >= 0.65) return {{ txt: 'AP', bar: 'bg-sky-400', col: 'text-sky-300' }};
      return {{ txt: 'HYB', bar: 'bg-violet-400', col: 'text-violet-300' }};
    }}
    function initials(name) {{
      const parts = name.replace(/['&]/g, ' ').split(/\\s+/).filter(Boolean);
      if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
      return name.slice(0, 2).toUpperCase();
    }}

    function renderSlots() {{
      const wrap = document.getElementById('draft-slots');
      wrap.innerHTML = SLOTS.map(s => {{
        const picked = draftState[s.id];
        const info = ROSTER[picked] || {{ ad: 0.5, ap: 0.5, true: 0, archetype: '' }};
        const badge = dmgBadge(info);
        const isAct = activeSlot === s.id;
        const activeCls = isAct ? (s.isEnemy ? 'slot-enemy-active' : 'slot-active') : '';
        return `
          <button data-slot="${{s.id}}" class="slot-btn text-left p-3 rounded-xl bg-[var(--card)] border border-[var(--border)] ${{activeCls}} flex flex-col justify-between gap-1.5">
            <div class="flex items-center justify-between text-xs">
              <span class="${{s.isEnemy ? 'text-[var(--error)]' : 'text-[var(--muted-foreground)]'}} font-semibold">${{s.icon}} ${{s.label}}</span>
              <span class="font-mono text-[11px] ${{badge.col}}">${{badge.txt}}</span>
            </div>
            <div class="font-bold text-sm truncate">${{picked}}</div>
            <div class="text-[11px] text-[var(--muted-foreground)] truncate">${{info.archetype}}</div>
          </button>
        `;
      }}).join('');
      wrap.querySelectorAll('.slot-btn').forEach(btn => {{
        btn.addEventListener('click', () => {{
          activeSlot = btn.dataset.slot;
          const slotObj = SLOTS.find(x => x.id === activeSlot);
          activeRoleFilter = slotObj.defaultRole;
          document.getElementById('grid-search').value = '';
          renderSlots();
          renderRolePills();
          renderGrid();
        }});
      }});
    }}

    function renderRolePills() {{
      const roles = ['TOP', 'JUNGLE', 'MID', 'ADC', 'SUPPORT', 'ALL'];
      const wrap = document.getElementById('role-filter-pills');
      wrap.innerHTML = roles.map(r => {{
        const count = r === 'ALL' ? DATA.meta.total_roster : BY_ROLE[r].length;
        const act = activeRoleFilter === r;
        const cls = act
          ? 'bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold'
          : 'bg-[var(--background)] text-[var(--muted-foreground)] border border-[var(--border)]';
        return `<button data-role="${{r}}" class="role-pill px-2 py-1 rounded-md ${{cls}}">${{r}} (${{count}})</button>`;
      }}).join('');
      wrap.querySelectorAll('.role-pill').forEach(b => {{
        b.addEventListener('click', () => {{
          activeRoleFilter = b.dataset.role;
          renderRolePills();
          renderGrid();
        }});
      }});
    }}

    function renderGrid() {{
      const slotObj = SLOTS.find(x => x.id === activeSlot);
      document.getElementById('grid-title').textContent = `Sélection par carrés : ${{slotObj.icon}} ${{slotObj.label}}`;
      const qRaw = document.getElementById('grid-search').value.trim();
      const q = cleanName(qRaw);

      let list = activeRoleFilter === 'ALL' ? Object.keys(ROSTER).sort() : [...BY_ROLE[activeRoleFilter]];
      if (q) {{
        // Search across ALL 169 champions if user types a query, ranked by substring / Levenshtein
        const universe = Object.keys(ROSTER);
        list = universe
          .map(name => {{
            const cn = cleanName(name);
            const starts = cn.startsWith(q) ? 2 : (cn.includes(q) ? 1 : 0);
            const dist = lev(q, cn.slice(0, Math.max(q.length, 3)));
            return {{ name, starts, dist, fullDist: lev(q, cn) }};
          }})
          .filter(x => x.starts > 0 || x.dist <= 2 || x.fullDist <= 2)
          .sort((a, b) => b.starts - a.starts || a.dist - b.dist || a.fullDist - b.fullDist || a.name.localeCompare(b.name))
          .map(x => x.name);
      }}

      document.getElementById('grid-count').textContent = `${{list.length}} affiché(s)`;
      const grid = document.getElementById('champ-grid');
      grid.innerHTML = list.map(name => {{
        const info = ROSTER[name];
        const b = dmgBadge(info);
        const isPickedHere = draftState[activeSlot] === name;
        const isEnemy = draftState.ENEMY_TOP === name;
        const isAlly = ['JUNGLE','MID','ADC','SUPPORT'].some(k => draftState[k] === name);
        let ring = 'border-[var(--border)]';
        if (isPickedHere) ring = slotObj.isEnemy ? 'border-[var(--error)] ring-2 ring-red-500/40' : 'border-[var(--primary)] ring-2 ring-sky-400/40';
        else if (isEnemy) ring = 'border-[var(--error)]';
        else if (isAlly) ring = 'border-[var(--success)]';
        const exactDot = info.in_top_matchups ? '<span class="w-1.5 h-1.5 rounded-full bg-emerald-400" title="Score exact dans matchups.json"></span>' : '';
        return `
          <button data-champ="${{name}}" class="champ-square relative overflow-hidden rounded-lg bg-[var(--background)] border ${{ring}} p-2 flex flex-col items-center justify-between text-center min-h-[76px]">
            <span class="absolute top-0 left-0 right-0 h-1 ${{b.bar}}"></span>
            <div class="w-full flex items-center justify-between text-[10px] mt-0.5">
              <span class="font-mono ${{b.col}}">${{b.txt}}</span>
              ${{exactDot}}
            </div>
            <div class="text-sm font-extrabold tracking-tight leading-none my-1">${{initials(name)}}</div>
            <div class="text-[11px] font-medium leading-tight truncate w-full" title="${{name}}">${{name}}</div>
          </button>
        `;
      }}).join('');

      grid.querySelectorAll('.champ-square').forEach(btn => {{
        btn.addEventListener('click', () => {{
          draftState[activeSlot] = btn.dataset.champ;
          renderSlots();
          renderGrid();
          renderRecommendations();
        }});
      }});
    }}

    function computeSynergyJS(champ, allies) {{
      const p = DATA.profiles[champ];
      const members = [{{
        ad: p.damage_profile.ad, ap: p.damage_profile.ap, true: p.damage_profile.true,
        frontline: p.stats.frontline, engage: p.stats.engage
      }}];
      allies.forEach(a => {{
        const r = ROSTER[a];
        if (r) members.push({{ ad: r.ad, ap: r.ap, true: r.true, frontline: r.frontline, engage: r.engage }});
      }});
      const n = members.length;
      const ad = members.reduce((s, m) => s + m.ad, 0) / n;
      const ap = members.reduce((s, m) => s + m.ap, 0) / n;
      const tr = members.reduce((s, m) => s + m.true, 0) / n;
      let H = 0;
      [ad, ap, tr].forEach(x => {{ if (x > 1e-9) H -= x * Math.log2(x); }});
      const normH = H / Math.log2(3);
      const fl = members.reduce((s, m) => s + m.frontline, 0) / n;
      const eng = members.reduce((s, m) => s + m.engage, 0) / n;
      const penalty = ad > 0.82 ? 0.25 : 0;
      const syn = Math.max(0, Math.min(1, 0.45 * normH + 0.30 * Math.min(1, fl / 5.5) + 0.25 * Math.min(1, eng / 5.5) - penalty));
      return {{ syn, ad: Math.round(ad * 100), ap: Math.round(ap * 100), tr: Math.round(tr * 100), normH, fl: fl.toFixed(1), eng: eng.toFixed(1) }};
    }}

    function renderRecommendations() {{
      const opponent = draftState.ENEMY_TOP;
      const allies = [draftState.JUNGLE, draftState.MID, draftState.ADC, draftState.SUPPORT];
      document.getElementById('shap-vs-label').textContent = `vs ${{opponent}}`;

      const bayesMap = {{}};
      DATA.pillar4_stats_causal.bayesian.champions.forEach(c => bayesMap[c.champion] = c.bayesian_winrate);
      const patchMap = DATA.pillar5_nlp_explain.patch_nlp.impacts;

      const recs = [];
      DATA.meta.pool.forEach(champ => {{
        if (champ === opponent) return;
        const m = DATA.raw_matchups[champ].matchups;
        let rawScore = m[opponent];
        let tag = '';
        if (rawScore === undefined) {{
          if (DATA.imputed_lookup[champ]?.[opponent] !== undefined) {{
            rawScore = DATA.imputed_lookup[champ][opponent];
            tag = ' (ALS)';
          }} else {{
            // Off-meta enemy top: cold-start heuristic based on enemy damage/archetype
            const oppR = ROSTER[opponent];
            rawScore = 3.0;
            if (champ === 'Malphite' && oppR && oppR.ad >= 0.75) rawScore = 4.0;
            else if (champ === 'Ornn' && oppR && oppR.frontline <= 3) rawScore = 3.8;
            tag = ' (Cold-Start)';
          }}
        }}
        const phiLane = (rawScore - 3) * 11;
        const phiMastery = ((bayesMap[champ] || 0.5) - 0.5) * 40;
        const synInfo = computeSynergyJS(champ, allies);
        const phiSyn = (synInfo.syn - 0.6) * 20;
        const phiPatch = ((patchMap[champ]?.score) || 0) * 8;
        const phiMeta = ((DATA.profiles[champ].meta.win_rate) - 0.5) * 150;
        const total = +(50 + phiLane + phiMastery + phiSyn + phiPatch + phiMeta).toFixed(1);
        recs.push({{
          champ, rawScore, tag, total, synInfo,
          phi: {{ Lane: +phiLane.toFixed(1), Maîtrise: +phiMastery.toFixed(1), Compo: +phiSyn.toFixed(1), Patch: +phiPatch.toFixed(1), Méta: +phiMeta.toFixed(1) }}
        }});
      }});
      recs.sort((a, b) => b.total - a.total);

      document.getElementById('shap-cards').innerHTML = recs.slice(0, 4).map((r, idx) => {{
        const chips = Object.entries(r.phi).map(([k, v]) => {{
          const col = v >= 0 ? 'text-[var(--success)]' : 'text-[var(--error)]';
          return `<span class="px-1.5 py-0.5 rounded bg-[var(--card)] border border-[var(--border)] ${{col}} font-mono">${{k}} ${{v >= 0 ? '+' : ''}}${{v}}</span>`;
        }}).join('');
        return `
          <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] space-y-1.5">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex items-center gap-2">
                <span class="text-xs font-mono px-1.5 py-0.5 rounded bg-[var(--card)] border border-[var(--border)]">#${{idx + 1}}</span>
                <span class="font-semibold text-sm">${{r.champ}}</span>
                <span class="text-xs text-[var(--muted-foreground)]">${{r.rawScore}}/5${{r.tag}}</span>
              </div>
              <span class="text-sm font-bold text-[var(--primary)] font-mono">${{r.total}}</span>
            </div>
            <div class="flex flex-wrap gap-1 text-[11px]">${{chips}}</div>
            <div class="text-[11px] text-[var(--muted-foreground)]">
              5v5 : AD ${{r.synInfo.ad}}% / AP ${{r.synInfo.ap}}% / True ${{r.synInfo.tr}}% • H=${{r.synInfo.normH.toFixed(2)}} • Frontline ${{r.synInfo.fl}}/10
            </div>
          </div>
        `;
      }}).join('');

      const top = recs[0];
      const pc = DATA.profiles[top.champ];
      const po = DATA.profiles[opponent];
      const oppRoster = ROSTER[opponent];
      document.getElementById('scouting-box').innerHTML = `
        <div class="font-semibold text-[var(--primary)]">Scouting NLG : ${{top.champ}} vs ${{opponent}}</div>
        <div><span class="text-[var(--muted-foreground)]">Power Spike :</span> ${{pc.power_spike}} vs ${{po ? po.power_spike : (oppRoster.archetype + ' (Early ' + oppRoster.early + '/Late ' + oppRoster.late + ')')}}</div>
        <div><span class="text-[var(--muted-foreground)]">Item clé :</span> ${{po ? po.counter_item : (oppRoster.ap >= 0.65 ? 'Résistance Magique / Mercury' : 'Plated Steelcaps / Armure')}}</div>
        <div class="text-[var(--muted-foreground)]">${{top.synInfo.ad > 80 ? '⚠️ Alerte Full AD (>80%) : privilégie un pick AP (Malphite, Mordekaiser, Ornn).' : '✅ Compo 5v5 équilibrée en dégâts & frontline.'}}</div>
      `;
    }}

    document.getElementById('grid-search').addEventListener('input', renderGrid);
    renderSlots();
    renderRolePills();
    renderGrid();
    renderRecommendations();

    // --- Tab 2: Game Theory ---
    const nash = DATA.pillar1_game_theory.nash;
    document.getElementById('nash-meta').textContent = `Valeur du jeu = ${{nash.game_value}} • Gap d'exploitabilité = ${{nash.exploitability_gap}} (${{nash.iterations}} itérations)`;
    document.getElementById('nash-bars').innerHTML = Object.entries(nash.mixed_strategy).map(([c, p]) => `
      <div class="flex items-center gap-2 text-xs">
        <span class="w-24 truncate">${{c}}</span>
        <div class="flex-1 h-3 rounded bg-[var(--background)] overflow-hidden">
          <div class="h-full bg-[var(--primary)]" style="width:${{Math.min(100, p * 100)}}%"></div>
        </div>
        <span class="w-14 text-right font-mono">${{(p * 100).toFixed(1)}}%</span>
      </div>
    `).join('');

    const optPool = DATA.pillar1_game_theory.optimal_pool_3;
    document.getElementById('pool-opt-box').innerHTML = `
      <div class="font-semibold text-[var(--success)]">Pool Minimal Optimal (Set Cover, k=3) : ${{optPool.optimal_pool.join(' + ')}}</div>
      <div>Couverture méta (score &ge;4/5) : <b>${{optPool.meta_coverage_pct}}%</b> (${{optPool.opponents_countered}}/${{optPool.total_opponents}} adversaires)</div>
      <div>Winrate moyen espéré : <b>${{(optPool.expected_winrate * 100).toFixed(2)}}%</b> • Pire score : ${{optPool.worst_case_score}}/5</div>
    `;
    const ab = DATA.pillar1_game_theory.alpha_beta_draft;
    document.getElementById('alphabeta-box').innerHTML = `
      <div class="font-semibold text-[var(--accent)]">Solveur Minimax Alpha-Beta (Blue vs Red)</div>
      <div>${{ab.optimal_sequence.map(s => `<span class="font-mono">${{s.side}} ${{s.action.toUpperCase()}} ${{s.champion}}</span>`).join(' &rarr; ')}}</div>
      <div class="text-[var(--muted-foreground)]">Nœuds évalués : ${{ab.nodes_evaluated}} • Coupes Alpha-Beta : ${{ab.alpha_beta_prunes}} • Valeur Blue : ${{ab.optimal_blue_value}}</div>
    `;
    document.getElementById('blind-table').innerHTML = DATA.pillar1_game_theory.blind_picks.map(r => `
      <tr>
        <td class="py-1.5 font-medium">${{r.champion}}</td>
        <td class="font-mono text-[var(--primary)]">${{r.blind_pick_index}}</td>
        <td class="font-mono">${{r.expected_score}}</td>
        <td class="font-mono">${{r.wald_min}}/5</td>
        <td class="font-mono">${{r.savage_max_regret}}</td>
        <td class="font-mono">${{(r.hard_matchup_risk * 100).toFixed(1)}}%</td>
      </tr>
    `).join('');
    document.getElementById('ban-table').innerHTML = DATA.pillar1_game_theory.optimal_bans.map(r => `
      <tr>
        <td class="py-1.5 font-medium">${{r.ban_target}}</td>
        <td class="font-mono text-[var(--success)]">+${{r.expected_wr_gain_pct}}%</td>
        <td class="font-mono">${{r.meta_pick_rate_pct}}%</td>
        <td>${{r.best_pool_answer}} (${{r.best_pool_score}}/5)</td>
      </tr>
    `).join('');

    // --- Tab 3: Heatmap & RecSys ---
    const als = DATA.pillar2_recommender.matrix_factorization;
    document.getElementById('als-badge').textContent = `ALS k=${{als.n_factors}} • RMSE=${{als.train_rmse}} • ${{als.missing_entries_predicted}} imputations`;
    function scoreBg(s) {{
      if (s >= 4.5) return 'background:rgba(34,197,94,0.35);';
      if (s >= 3.5) return 'background:rgba(56,189,248,0.28);';
      if (s >= 2.5) return 'background:rgba(156,163,175,0.20);';
      if (s >= 1.5) return 'background:rgba(245,158,11,0.30);';
      return 'background:rgba(239,68,68,0.35);';
    }}
    const oppsShow = DATA.meta.opponents.slice(0, 20);
    let hHtml = '<thead><tr><th class="p-1 text-left">Pool \\ Adv</th>' + oppsShow.map(o => `<th class="p-1 text-center">${{o.slice(0, 4)}}</th>`).join('') + '</tr></thead><tbody>';
    DATA.meta.pool.forEach(c => {{
      hHtml += `<tr><td class="p-1 font-medium whitespace-nowrap">${{c}}</td>`;
      oppsShow.forEach(o => {{
        if (c === o) {{ hHtml += '<td class="p-0.5 text-center text-[var(--muted-foreground)]">—</td>'; return; }}
        const exact = DATA.raw_matchups[c].matchups[o];
        if (exact !== undefined) {{
          hHtml += `<td class="p-0.5"><span class="heat-cell" style="${{scoreBg(exact)}}">${{exact}}</span></td>`;
        }} else {{
          const pred = DATA.imputed_lookup[c]?.[o] || 3.0;
          hHtml += `<td class="p-0.5"><span class="heat-cell border border-dashed border-[var(--primary)]" style="${{scoreBg(pred)}}" title="Prédit par ALS">${{pred.toFixed(1)}}*</span></td>`;
        }}
      }});
      hHtml += '</tr>';
    }});
    hHtml += '</tbody>';
    document.getElementById('heatmap-table').innerHTML = hHtml;

    document.getElementById('bt-list').innerHTML = DATA.pillar2_recommender.bradley_terry.map(r =>
      `<div class="flex justify-between"><span>${{r.champion}}</span><span class="font-mono">Elo ${{r.elo_equivalent}} (s=${{r.bt_strength}})</span></div>`
    ).join('');
    document.getElementById('glicko-list').innerHTML = DATA.pillar2_recommender.glicko2.map(r =>
      `<div class="flex justify-between"><span>${{r.champion}} (${{r.games_played}}g)</span><span class="font-mono">${{r.glicko2_rating}} &plusmn; ${{r.rating_deviation_rd}}</span></div>`
    ).join('');
    document.getElementById('bandit-list').innerHTML = DATA.pillar2_recommender.bandit_darius.arms.slice(0, 6).map(a =>
      `<div class="flex justify-between"><span>${{a.champion}}</span><span class="font-mono">UCB=${{a.ucb1_score}} | TS=${{a.thompson_sample}}</span></div>`
    ).join('');

    // --- Tab 4: Counter Graph SVG ---
    (function renderGraph() {{
      const svg = document.getElementById('counter-svg');
      const pool = DATA.meta.pool;
      const cx = 230, cy = 180, rad = 130;
      const pos = {{}};
      pool.forEach((c, i) => {{
        const ang = (2 * Math.PI * i) / pool.length - Math.PI / 2;
        pos[c] = {{ x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang) }};
      }});
      let out = `<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="var(--primary)"/></marker></defs>`;
      DATA.pillar3_graph.pool_edges.forEach(e => {{
        const p1 = pos[e.source], p2 = pos[e.target];
        if (!p1 || !p2) return;
        const dx = p2.x - p1.x, dy = p2.y - p1.y, d = Math.hypot(dx, dy) || 1;
        out += `<line x1="${{p1.x + (dx/d)*28}}" y1="${{p1.y + (dy/d)*28}}" x2="${{p2.x - (dx/d)*30}}" y2="${{p2.y - (dy/d)*30}}" stroke="var(--primary)" stroke-opacity="${{e.weight >= 2 ? 0.9 : 0.45}}" stroke-width="${{e.weight >= 2 ? 2.2 : 1.2}}" marker-end="url(#arr)"/>`;
      }});
      pool.forEach(c => {{
        const p = pos[c];
        out += `<circle cx="${{p.x}}" cy="${{p.y}}" r="26" fill="var(--card)" stroke="var(--primary)" stroke-width="1.5"/>`;
        out += `<text x="${{p.x}}" y="${{p.y + 4}}" text-anchor="middle" font-size="12" fill="var(--foreground)">${{c.slice(0, 7)}}</text>`;
      }});
      svg.innerHTML = out;
    }})();

    document.getElementById('pagerank-list').innerHTML = DATA.pillar3_graph.pagerank.slice(0, 8).map((r, i) =>
      `<div class="flex justify-between"><span>#${{i + 1}} ${{r.champion}}</span><span class="font-mono">PR=${{r.pagerank_dominance}} (counters: ${{r.out_counters}})</span></div>`
    ).join('');
    const cyc = DATA.pillar3_graph.rps_cycles;
    const comm = DATA.pillar3_graph.communities;
    document.getElementById('cycles-box').innerHTML = `
      <div><b>${{cyc.total_3_cycles}}</b> cycles Pierre-Feuille-Ciseaux • Modularité Q = <b>${{comm.modularity_q}}</b> (${{comm.community_count}} communautés)</div>
      ${{cyc.top_cycles.slice(0, 4).map(c => `<div class="font-mono text-[var(--primary)]">${{c.cycle.join(' &rarr; ')}} (force ${{c.strength}})</div>`).join('')}}
    `;

    // --- Tab 5: Bayesian, Causal, Monte Carlo, Tilt ---
    function runLiveMC() {{
      const wr = parseFloat(document.getElementById('mc-wr').value) / 100;
      const games = parseInt(document.getElementById('mc-games').value, 10);
      document.getElementById('mc-wr-val').textContent = (wr * 100).toFixed(1) + '%';
      document.getElementById('mc-games-val').textContent = games;
      let hit = 0, finals = [];
      const sims = 600;
      for (let s = 0; s < sims; s++) {{
        let lp = 1200, reached = false;
        for (let g = 0; g < games; g++) {{
          lp = Math.random() < wr ? lp + 22 : Math.max(0, lp - 20);
          if (lp >= 1600) reached = true;
        }}
        if (reached) hit++;
        finals.push(lp);
      }}
      finals.sort((a, b) => a - b);
      document.getElementById('mc-live-out').innerHTML = `
        Probabilité +400 LP (1200 &rarr; 1600) : <b class="text-[var(--success)]">${{((hit / sims) * 100).toFixed(1)}}%</b> •
        Médiane : <b>${{finals[Math.floor(sims * 0.5)]}} LP</b> (P10: ${{finals[Math.floor(sims * 0.1)]}} / P90: ${{finals[Math.floor(sims * 0.9)]}})
      `;
    }}
    document.getElementById('mc-wr').addEventListener('input', runLiveMC);
    document.getElementById('mc-games').addEventListener('input', runLiveMC);
    runLiveMC();

    document.getElementById('mc-presets').innerHTML = Object.entries(DATA.pillar4_stats_causal.monte_carlo.strategies).map(([k, v]) =>
      `<div class="flex justify-between"><span>${{k}} (WR ${{(v.assumed_winrate * 100).toFixed(1)}}%)</span><span class="font-mono">P(cible)=${{v.prob_reach_target_pct}}% • Méd=${{v.median_final_lp}} LP</span></div>`
    ).join('');

    const causal = DATA.pillar4_stats_causal.causal;
    document.getElementById('causal-box').innerHTML = `
      <div class="font-semibold text-[var(--primary)]">Inférence Causale (Propensity Stratification)</div>
      <div>Différence naïve : <b>${{(causal.naive_difference * 100).toFixed(2)}}%</b> • Effet Causal Net (ATE) : <b class="text-[var(--success)]">${{(causal.causal_ate_counterpick * 100).toFixed(2)}}%</b></div>
      <div class="text-[var(--muted-foreground)]">${{causal.interpretation}}</div>
    `;
    const tilt = DATA.pillar4_stats_causal.tilt;
    document.getElementById('tilt-box').innerHTML = `
      <div class="font-semibold text-[var(--warning)]">Chaîne de Markov &amp; Tilt (Wald-Wolfowitz Z=${{tilt.wald_wolfowitz_z}})</div>
      <div>P(Win|Win)=${{(tilt.markov_p_win_after_win * 100).toFixed(1)}}% • P(Win|2 Losses)=${{(tilt.markov_p_win_after_2_losses * 100).toFixed(1)}}% (Drop: ${{tilt.tilt_drop_pct}} pts)</div>
      <div class="text-[var(--muted-foreground)]">${{tilt.advice}}</div>
    `;
    const sprt = DATA.pillar4_stats_causal.sprt;
    document.getElementById('sprt-box').innerHTML = `
      <div class="font-semibold">Test A/B Séquentiel (Wald SPRT)</div>
      <div>LLR=${{sprt.log_likelihood_ratio}} • Bayes Factor BF10=${{sprt.bayes_factor_bf10}} • Décision : <b>${{sprt.decision}}</b></div>
    `;
    document.getElementById('bayes-table').innerHTML = DATA.pillar4_stats_causal.bayesian.champions.map(c => `
      <tr>
        <td class="py-1.5 font-medium">${{c.champion}}</td>
        <td class="font-mono">${{c.games}}</td>
        <td class="font-mono">${{(c.raw_winrate * 100).toFixed(1)}}%</td>
        <td class="font-mono font-semibold text-[var(--primary)]">${{(c.bayesian_winrate * 100).toFixed(1)}}%</td>
        <td class="font-mono">${{c.shrinkage_delta >= 0 ? '+' : ''}}${{(c.shrinkage_delta * 100).toFixed(1)}}%</td>
        <td class="font-mono">[${{(c.ci_95_low * 100).toFixed(1)}}% ; ${{(c.ci_95_high * 100).toFixed(1)}}%]</td>
      </tr>
    `).join('');

    // --- Tab 6: Patch NLP & Drift ---
    document.getElementById('patch-list').innerHTML = DATA.pillar5_nlp_explain.patch_nlp.ranked_impacts.map(p => {{
      const badge = p.verdict === 'BUFF' ? 'text-[var(--success)]' : (p.verdict === 'NERF' ? 'text-[var(--error)]' : 'text-[var(--warning)]');
      return `
        <div class="flex items-center justify-between p-2 rounded bg-[var(--background)] border border-[var(--border)]">
          <div><b>${{p.champion}}</b> <span class="text-[var(--muted-foreground)]">(${{p.changes.length}} changements)</span></div>
          <div class="font-mono ${{badge}}">${{p.verdict}} (${{p.score >= 0 ? '+' : ''}}${{p.score}})</div>
        </div>
      `;
    }}).join('');
    const drift = DATA.pillar6_engineering.meta_drift;
    const riot = DATA.pillar6_engineering.riot_client_status;
    document.getElementById('drift-box').innerHTML = `
      <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] space-y-1">
        <div>Transition : <b>${{drift.patch_transition}}</b> • Statut : <b>${{drift.drift_severity}}</b></div>
        <div class="font-mono">JSD = ${{drift.jensen_shannon_divergence}} • PSI = ${{drift.population_stability_index_psi}}</div>
      </div>
      <div class="space-y-1">
        ${{drift.pool_alerts.map(a => `<div class="p-2 rounded border border-[var(--error)] text-[var(--error)]">${{a}}</div>`).join('')}}
      </div>
      <div class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] space-y-1">
        <div class="font-semibold">Architecture de connexion aux vraies données</div>
        <div class="text-[var(--muted-foreground)]">• Catalogue 169 champions : Data Dragon (<code>ddragon.leagueoflegends.com</code>, gratuit sans clé).</div>
        <div class="text-[var(--muted-foreground)]">• Tes vraies games &amp; maîtrises : Riot API <code>match-v5</code> + <code>champion-mastery-v4</code> (via variable <code>RIOT_API_KEY</code>) ou logging SQLite local.</div>
        <div class="text-[var(--muted-foreground)]">• Statut actuel : <b>${{riot.source}}</b> (patch ${{riot.patch}}).</div>
      </div>
    `;
  </script>
</body>
</html>
"""
    return html


def export_dashboard(output_path: Path, embed_theme_vars: bool = True) -> Path:
    bundle = compute_full_analytics_bundle()
    html = build_dashboard_html(bundle, embed_theme_vars=embed_theme_vars)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
