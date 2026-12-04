#!/usr/bin/env python3
"""Synchronisation one-shot des vraies parties & maîtrises via Riot Games API.

Usage sur ton PC :
    1. Crée un fichier `.env` (ou `.env-riotkeys.txt`) à la racine du dépôt contenant :
           RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
    2. Lance :
           python3 sync_riot.py "MonPseudo#EUW" --region euw1 --routing europe --count 60

Confidentialité garantie :
    - Ton Riot ID, ton PUUID et ta clé API ne sont JAMAIS écrits dans les fichiers JSON générés.
    - Les fichiers `.env*` sont ignorés par `.gitignore`.
    - Une fois l'export fait, tout le projet fonctionne 100 % hors-ligne même après expiration (24h) de la clé Dev.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"


def load_riot_api_key(env_file: Path | None = None) -> str | None:
    """Charge la clé RIOT_API_KEY depuis l'environnement, `.env` ou `.env-riotkeys.txt`."""
    if os.environ.get("RIOT_API_KEY"):
        return os.environ["RIOT_API_KEY"].strip()

    candidates = [env_file] if env_file else [
        ROOT_DIR / ".env",
        ROOT_DIR / ".env-riotkeys.txt",
        ROOT_DIR / ".env.txt",
    ]
    for path in candidates:
        if not path or not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                if key.strip().upper() == "RIOT_API_KEY" and val.strip():
                    return val.strip().strip('"').strip("'")
            elif line.startswith("RGAPI-"):
                return line
    return None


def _riot_get(url: str, api_key: str, timeout: int = 10) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "X-Riot-Token": api_key,
            "User-Agent": "LoL-Draft-Intelligence/2.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_latest_ddragon_champions() -> tuple[str, dict[int, str]]:
    """Récupère la dernière version Data Dragon et le mapping championId -> nom (sans clé API)."""
    versions = json.loads(
        urllib.request.urlopen("https://ddragon.leagueoflegends.com/api/versions.json", timeout=10)
        .read()
        .decode("utf-8")
    )
    latest = versions[0]
    champ_json = json.loads(
        urllib.request.urlopen(
            f"https://ddragon.leagueoflegends.com/cdn/{latest}/data/en_US/champion.json",
            timeout=10,
        )
        .read()
        .decode("utf-8")
    )
    id_to_name = {int(v["key"]): v["name"] for v in champ_json["data"].values()}
    return latest, id_to_name


def sanitize_match_record(
    game_id: int,
    patch: str,
    champion: str,
    opponent: str,
    matchup_score: int,
    mastery_norm: float,
    won: bool,
    cs_at_10: float,
    kills: int,
    deaths: int,
    assists: int,
    duration_min: float,
    mmr_after: int,
) -> dict[str, Any]:
    """Produit une entrée 100 % anonymisée compatible avec `sample_match_history.json`."""
    lp_delta = 22 if won else -20
    return {
        "game_id": game_id,
        "patch": patch,
        "champion": champion,
        "opponent": opponent,
        "matchup_score": matchup_score,
        "is_counterpick": matchup_score >= 4,
        "mastery": round(mastery_norm, 3),
        "won": won,
        "lp_delta": lp_delta,
        "mmr_after": mmr_after,
        "cs_at_10": round(cs_at_10, 1),
        "kda": f"{kills}/{deaths}/{assists}",
        "duration_min": round(duration_min, 1),
        "build_variant": "A_standard" if game_id % 2 == 0 else "B_experimental",
    }


def sync_account(
    riot_id: str,
    api_key: str,
    region: str = "euw1",
    routing: str = "europe",
    count: int = 50,
    out_history: Path = DATA_DIR / "synced_match_history.json",
) -> dict[str, Any]:
    """Télécharge les maîtrises + dernières games Ranked et sauvegarde un JSON 100 % anonymisé."""
    if "#" not in riot_id:
        raise ValueError("Format attendu pour Riot ID : 'Pseudo#TAG' (ex. 'Pseudo#EUW').")
    game_name, tag_line = riot_id.split("#", 1)
    q_name = urllib.parse.quote(game_name.strip())
    q_tag = urllib.parse.quote(tag_line.strip())

    # 1. Data Dragon (mapping officiel ID -> Nom champion + patch)
    latest_patch, id_to_name = fetch_latest_ddragon_champions()

    # 2. Account-v1 -> PUUID (utilisé uniquement en mémoire, jamais enregistré sur disque)
    acc = _riot_get(
        f"https://{routing}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{q_name}/{q_tag}",
        api_key,
    )
    puuid = acc["puuid"]

    # 3. Champion-Mastery-v4 -> points de maîtrise par champion
    masteries_raw = _riot_get(
        f"https://{region}.api.riotgames.com/lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}",
        api_key,
    )
    mastery_points: dict[str, int] = {}
    for m in masteries_raw:
        cname = id_to_name.get(int(m["championId"]))
        if cname:
            mastery_points[cname] = int(m["championPoints"])
    max_pts = max(mastery_points.values(), default=1)

    # 4. Match-v5 -> derniers matchs Ranked Solo/Duo (420) & Flex (440)
    match_ids = _riot_get(
        f"https://{routing}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids?type=ranked&start=0&count={min(count, 100)}",
        api_key,
    )

    matchups_local = json.loads((DATA_DIR / "matchups.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    mmr = 1500

    for idx, mid in enumerate(reversed(match_ids), start=1):
        time.sleep(0.08)  # Respecte largement la limite 20 req/s
        try:
            detail = _riot_get(
                f"https://{routing}.api.riotgames.com/lol/match/v5/matches/{mid}",
                api_key,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(2.0)
                continue
            raise

        info = detail.get("info", {})
        parts = info.get("participants", [])
        me = next((p for p in parts if p.get("puuid") == puuid), None)
        if not me:
            continue

        my_champ = me.get("championName", "Unknown")
        my_pos = me.get("teamPosition", "")
        opp = next(
            (
                p.get("championName", "Unknown")
                for p in parts
                if p.get("teamId") != me.get("teamId") and p.get("teamPosition") == my_pos
            ),
            "Unknown",
        )
        won = bool(me.get("win", False))
        mmr += 22 if won else -20
        duration_min = float(info.get("gameDuration", 1800)) / 60.0
        total_cs = float(me.get("totalMinionsKilled", 0) + me.get("neutralMinionsKilled", 0))
        cs_at_10 = (total_cs / max(duration_min, 1.0)) * 10.0
        patch_parts = str(info.get("gameVersion", latest_patch)).split(".")
        patch = ".".join(patch_parts[:2]) if len(patch_parts) >= 2 else latest_patch

        m_score = matchups_local.get(my_champ, {}).get("matchups", {}).get(opp, 3)
        m_norm = min(1.0, max(0.2, mastery_points.get(my_champ, 5000) / max_pts))

        records.append(
            sanitize_match_record(
                game_id=idx,
                patch=patch,
                champion=my_champ,
                opponent=opp,
                matchup_score=m_score,
                mastery_norm=m_norm,
                won=won,
                cs_at_10=cs_at_10,
                kills=int(me.get("kills", 0)),
                deaths=int(me.get("deaths", 0)),
                assists=int(me.get("assists", 0)),
                duration_min=duration_min,
                mmr_after=mmr,
            )
        )

    out_history.parent.mkdir(parents=True, exist_ok=True)
    out_history.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    top_masteries = sorted(mastery_points.items(), key=lambda kv: -kv[1])[:15]
    return {
        "ddragon_patch": latest_patch,
        "games_exported": len(records),
        "output_file": str(out_history),
        "top_masteries": top_masteries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import one-shot anonymisé depuis Riot Games API.")
    parser.add_argument("riot_id", help="Riot ID au format 'Pseudo#TAG' (jamais enregistré dans les JSON).")
    parser.add_argument("--region", default="euw1", help="Région plateforme (défaut : euw1).")
    parser.add_argument("--routing", default="europe", help="Routage régional (défaut : europe).")
    parser.add_argument("--count", type=int, default=50, help="Nombre max de parties Ranked à importer (max 100).")
    parser.add_argument("--env-file", type=Path, default=None, help="Chemin vers .env ou .env-riotkeys.txt.")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "synced_match_history.json")
    args = parser.parse_args()

    api_key = load_riot_api_key(args.env_file)
    if not api_key:
        print(
            "Clé RIOT_API_KEY introuvable.\n"
            "Mets ta clé dans un fichier `.env` ou `.env-riotkeys.txt` à la racine du dépôt :\n"
            "    RIOT_API_KEY=RGAPI-xxxx-xxxx-xxxx-xxxx",
            file=sys.stderr,
        )
        sys.exit(1)

    summary = sync_account(
        riot_id=args.riot_id,
        api_key=api_key,
        region=args.region,
        routing=args.routing,
        count=args.count,
        out_history=args.out,
    )
    print(f"Export anonymisé terminé : {summary['games_exported']} parties -> {summary['output_file']}")
    print("Top maîtrises :", ", ".join(f"{c} ({pts:,} pts)" for c, pts in summary["top_masteries"][:8]))


if __name__ == "__main__":
    main()
