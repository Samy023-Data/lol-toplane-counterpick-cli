"""Pilier 6 (Partie A) — Data Engineering Gaming & Monitoring (Features #26 à #28).

26. Connecteur Riot Games API / Data Dragon (Token-Bucket Rate Limiter + Cache JSON + Fallback offline).
27. Base analytique SQLite (`MatchHistoryStore`) pour enregistrer ses parties et recalculer les modèles.
28. Détecteur de Drift de Méta inter-patchs (Divergence de Jensen-Shannon + Population Stability Index PSI).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .data_loader import DATA_DIR, load_match_history, load_profiles


# ---------------------------------------------------------------------------
# Feature #26 : Connecteur Riot API / Data Dragon (Token Bucket + Cache)
# ---------------------------------------------------------------------------
class TokenBucketRateLimiter:
    """Rate limiter Token Bucket respectant les quotas Riot API (ex. 20 req/s)."""

    def __init__(self, capacity: int = 20, refill_per_sec: float = 20.0) -> None:
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.last_refill = time.monotonic()

    def acquire(self, tokens: float = 1.0) -> bool:
        now = time.monotonic()
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_refill = now
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False


class RiotDataDragonClient:
    """Client HTTP léger pour Riot Games API v5 & Data Dragon avec cache et fallback offline.

    Ne stocke jamais de clé en dur : lit `RIOT_API_KEY` dans l'environnement.
    Sans réseau ou sans clé API, retombe proprement sur les données locales Data Dragon.
    """

    DDRAGON_BASE = "https://ddragon.leagueoflegends.com"

    def __init__(
        self,
        cache_dir: Path | None = None,
        api_key: str | None = None,
        offline_mode: bool = False,
    ) -> None:
        self.cache_dir = cache_dir or (DATA_DIR / ".cache_riot")
        self.api_key = api_key if api_key is not None else os.environ.get("RIOT_API_KEY")
        self.offline_mode = offline_mode
        self.limiter = TokenBucketRateLimiter(capacity=20, refill_per_sec=20.0)

    def _cache_path(self, key: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in key)
        return self.cache_dir / f"{safe}.json"

    def fetch_champion_catalog(self, patch: str = "14.21.1") -> dict[str, Any]:
        """Récupère le catalogue des champions (Cache -> Data Dragon -> Fallback local)."""
        cache_file = self._cache_path(f"ddragon_champs_{patch}")
        if cache_file.exists():
            return {
                "source": "local_cache",
                "patch": patch,
                "data": json.loads(cache_file.read_text(encoding="utf-8")),
            }

        if not self.offline_mode and self.limiter.acquire():
            url = f"{self.DDRAGON_BASE}/cdn/{patch}/data/fr_FR/champion.json"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LoL-Draft-Intel/2.0"})
                with urllib.request.urlopen(req, timeout=3) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                return {"source": "riot_ddragon_live", "patch": patch, "data": payload}
            except (urllib.error.URLError, TimeoutError, OSError):
                pass

        # Fallback offline déterministe basé sur champion_profiles.json
        local_profiles = load_profiles()
        return {
            "source": "offline_fallback",
            "patch": patch,
            "champion_count": len(local_profiles),
            "api_key_configured": bool(self.api_key),
            "rate_limiter_tokens_remaining": round(self.limiter.tokens, 2),
        }


# ---------------------------------------------------------------------------
# Feature #27 : Base Analytique SQLite (`MatchHistoryStore`)
# ---------------------------------------------------------------------------
class MatchHistoryStore:
    """Stockage analytique SQLite pour logger et requêter l'historique personnel de parties."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS matches (
        game_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patch TEXT NOT NULL,
        champion TEXT NOT NULL,
        opponent TEXT NOT NULL,
        matchup_score INTEGER NOT NULL,
        is_counterpick INTEGER NOT NULL,
        mastery REAL NOT NULL,
        won INTEGER NOT NULL,
        lp_delta INTEGER NOT NULL,
        mmr_after INTEGER NOT NULL,
        cs_at_10 REAL NOT NULL,
        kda TEXT NOT NULL,
        duration_min REAL NOT NULL,
        build_variant TEXT DEFAULT 'A_standard'
    );
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(self.SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def seed_from_json(self, history: list[dict[str, Any]] | None = None) -> int:
        rows = history if history is not None else load_match_history()
        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT INTO matches (
                patch, champion, opponent, matchup_score, is_counterpick,
                mastery, won, lp_delta, mmr_after, cs_at_10, kda, duration_min, build_variant
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    g["patch"],
                    g["champion"],
                    g["opponent"],
                    int(g["matchup_score"]),
                    1 if g["is_counterpick"] else 0,
                    float(g["mastery"]),
                    1 if g["won"] else 0,
                    int(g["lp_delta"]),
                    int(g["mmr_after"]),
                    float(g["cs_at_10"]),
                    str(g["kda"]),
                    float(g["duration_min"]),
                    str(g.get("build_variant", "A_standard")),
                )
                for g in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def log_match(
        self,
        champion: str,
        opponent: str,
        won: bool,
        matchup_score: int = 3,
        cs_at_10: float = 70.0,
        kda: str = "5/3/6",
        patch: str = "14.21",
        mastery: float = 0.70,
        duration_min: float = 29.0,
    ) -> int:
        last_mmr = self.conn.execute(
            "SELECT mmr_after FROM matches ORDER BY game_id DESC LIMIT 1"
        ).fetchone()
        base_mmr = int(last_mmr["mmr_after"]) if last_mmr else 1500
        lp_delta = 22 if won else -20
        cur = self.conn.execute(
            """
            INSERT INTO matches (
                patch, champion, opponent, matchup_score, is_counterpick,
                mastery, won, lp_delta, mmr_after, cs_at_10, kda, duration_min
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patch,
                champion,
                opponent,
                matchup_score,
                1 if matchup_score >= 4 else 0,
                mastery,
                1 if won else 0,
                lp_delta,
                base_mmr + lp_delta,
                cs_at_10,
                kda,
                duration_min,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def champion_kpi_summary(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                champion,
                COUNT(*) AS games,
                SUM(won) AS wins,
                ROUND(100.0 * SUM(won) / COUNT(*), 2) AS winrate_pct,
                ROUND(AVG(cs_at_10), 1) AS avg_cs_at_10,
                SUM(lp_delta) AS net_lp
            FROM matches
            GROUP BY champion
            ORDER BY winrate_pct DESC, games DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def export_all_as_dicts(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM matches ORDER BY game_id ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["won"] = bool(d["won"])
            d["is_counterpick"] = bool(d["is_counterpick"])
            out.append(d)
        return out


# ---------------------------------------------------------------------------
# Feature #28 : Tracking de Drift de Méta inter-patchs (JSD + PSI)
# ---------------------------------------------------------------------------
def compute_meta_drift(
    profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Mesure la dérive de la méta entre `patch_prev` (14.20) et `patch_curr` (14.21).

    Calcule :
    - Divergence de Jensen-Shannon (JSD, bornée dans [0, 1] en base 2) sur les pick-rates.
    - Population Stability Index (PSI) sur les pick-rates.
    - Top gagnants / perdants en winrate et pick-rate, avec alertes pour le champion pool.
    """
    champs = sorted(profiles.keys())
    p = [max(1e-6, float(profiles[c]["meta"]["pick_rate_prev"])) for c in champs]
    q = [max(1e-6, float(profiles[c]["meta"]["pick_rate"])) for c in champs]
    sp, sq = sum(p), sum(q)
    p = [v / sp for v in p]
    q = [v / sq for v in q]

    # Jensen-Shannon Divergence
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m))
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m))
    jsd = 0.5 * (kl_pm + kl_qm)

    # Population Stability Index (PSI)
    psi = sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))

    movers = []
    pool_alerts = []
    for c in champs:
        meta = profiles[c]["meta"]
        wr_delta = (meta["win_rate"] - meta["win_rate_prev"]) * 100.0
        pr_delta = (meta["pick_rate"] - meta["pick_rate_prev"]) * 100.0
        entry = {
            "champion": c,
            "in_player_pool": profiles[c]["in_player_pool"],
            "wr_delta_pct": round(wr_delta, 2),
            "pr_delta_pct": round(pr_delta, 3),
            "win_rate_curr_pct": round(meta["win_rate"] * 100.0, 2),
        }
        movers.append(entry)
        if profiles[c]["in_player_pool"] and wr_delta <= -1.0:
            pool_alerts.append(
                f"ALERTE NERF POOL : {c} perd {wr_delta:.2f} pts de WR sur le patch {meta['patch_curr']}."
            )

    movers_by_wr = sorted(movers, key=lambda x: -x["wr_delta_pct"])
    severity = "HIGH_SHIFT" if psi >= 0.10 else ("MODERATE_SHIFT" if psi >= 0.02 else "STABLE_META")

    return {
        "patch_transition": "14.20 -> 14.21",
        "jensen_shannon_divergence": round(jsd, 5),
        "population_stability_index_psi": round(psi, 5),
        "drift_severity": severity,
        "biggest_buffs": movers_by_wr[:5],
        "biggest_nerfs": list(reversed(movers_by_wr[-5:])),
        "pool_alerts": pool_alerts,
    }
