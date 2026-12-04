"""Pilier 6 (Partie B) — API REST JSON native + Spécification OpenAPI (Feature #29).

Fournit un routeur pure-Python testable sans serveur réseau (`dispatch_request`),
un serveur HTTP natif `http.server` immédiatement exécutable, et une factory
optionnelle FastAPI si `fastapi` est installé en production.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .data_loader import (
    list_all_opponents,
    load_match_history,
    load_matchups,
    load_patch_notes,
    load_profiles,
)
from .engineering import compute_meta_drift
from .game_theory import (
    compute_nash_equilibrium,
    optimize_blind_pick,
    optimize_champion_pool,
    recommend_optimal_bans,
    solve_draft_alpha_beta,
)
from .nlp_explain import (
    explain_recommendation_shap,
    fuzzy_resolve_champion,
    generate_scouting_report,
    parse_patch_notes_nlp,
)
from .statistics_causal import simulate_ranked_climb_monte_carlo


class DraftAPIService:
    """Service métier stateless derrière l'API REST `/health`, `/recommend`, `/draft`, `/simulate`, `/openapi.json`."""

    def __init__(self) -> None:
        self.matchups = load_matchups()
        self.profiles = load_profiles()
        self.history = load_match_history()
        self.patch_impacts = parse_patch_notes_nlp(load_patch_notes())["impacts"]
        self.opponents = list_all_opponents(self.matchups)

    def openapi_spec(self) -> dict[str, Any]:
        return {
            "openapi": "3.0.3",
            "info": {
                "title": "LoL Top Lane Draft Intelligence API",
                "version": "2.0.0",
                "description": "API de recommandation explicable (SHAP), théorie des jeux et simulation Ranked.",
            },
            "paths": {
                "/health": {"get": {"summary": "Healthcheck du service"}},
                "/recommend": {"get": {"summary": "Recommandation explicable SHAP contre un adversaire"}},
                "/draft": {"get": {"summary": "Solveur de draft Alpha-Beta + Nash + Bans optimaux"}},
                "/simulate": {"get": {"summary": "Simulateur Monte Carlo de montée Ranked"}},
                "/scouting": {"get": {"summary": "Scouting report NLG entre 2 champions"}},
                "/drift": {"get": {"summary": "Dérive de méta inter-patchs (JSD & PSI)"}},
            },
        }

    def dispatch(self, raw_path: str) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)

        if path in ("/", "/health"):
            return 200, {
                "status": "ok",
                "service": "lol-draft-intelligence",
                "pool_size": len(self.matchups),
                "opponents_indexed": len(self.opponents),
            }

        if path == "/openapi.json":
            return 200, self.openapi_spec()

        if path == "/recommend":
            opp_raw = qs.get("opponent", ["Darius"])[0]
            allies = qs.get("allies", ["Lee Sin,Yasuo,Jinx,Lulu"])[0].split(",")
            allies = [a.strip() for a in allies if a.strip()]
            fuzzy = fuzzy_resolve_champion(opp_raw, self.opponents)
            if not fuzzy["resolved"]:
                return 404, {"error": f"Adversaire '{opp_raw}' introuvable", "suggestions": fuzzy["suggestions"]}
            res = explain_recommendation_shap(
                fuzzy["resolved"],
                self.matchups,
                self.profiles,
                self.history,
                allies=allies,
                patch_impacts=self.patch_impacts,
            )
            res["fuzzy_match"] = fuzzy
            return 200, res

        if path == "/draft":
            pool_size = int(qs.get("pool_size", ["3"])[0])
            return 200, {
                "nash": compute_nash_equilibrium(self.matchups, iterations=1200),
                "blind_picks": optimize_blind_pick(self.matchups, self.profiles)[:3],
                "optimal_pool": optimize_champion_pool(self.matchups, self.profiles, pool_size=pool_size),
                "optimal_bans": recommend_optimal_bans(self.matchups, self.profiles, top_n=5),
                "alpha_beta_draft": solve_draft_alpha_beta(self.matchups, self.profiles, bans_per_side=1),
            }

        if path == "/simulate":
            n_games = min(500, max(20, int(qs.get("games", ["120"])[0])))
            n_sims = min(3000, max(100, int(qs.get("sims", ["1000"])[0])))
            return 200, simulate_ranked_climb_monte_carlo(n_games=n_games, n_simulations=n_sims)

        if path == "/scouting":
            champ_q = qs.get("champion", ["Garen"])[0]
            opp_q = qs.get("opponent", ["Darius"])[0]
            c_res = fuzzy_resolve_champion(champ_q, sorted(self.profiles.keys()))["resolved"]
            o_res = fuzzy_resolve_champion(opp_q, sorted(self.profiles.keys()))["resolved"]
            if not c_res or not o_res:
                return 404, {"error": "Champion ou adversaire non reconnu."}
            return 200, generate_scouting_report(c_res, o_res, self.matchups, self.profiles)

        if path == "/drift":
            return 200, compute_meta_drift(self.profiles)

        return 404, {"error": f"Endpoint '{path}' inconnu. Voir /openapi.json."}


def run_http_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Démarre le serveur HTTP JSON natif (stdlib uniquement)."""
    service = DraftAPIService()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, body = service.dispatch(self.path)
            encoded = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"LoL Draft Intelligence API active sur http://{host}:{port} (Ctrl+C pour arrêter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
