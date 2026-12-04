"""Pilier 3 — Graphes & Analyse de Réseaux de Match-ups (Features #11 à #15).

11. Graphe orienté pondéré des counters (Counter Network + export Graphviz DOT / GraphML).
12. PageRank & Eigenvector Centrality ("Meta Dominance Score").
13. Détection de cycles Pierre-Feuille-Ciseaux (Triangles intransitifs A > B > C > A).
14. Détection de communautés de méta (Label Propagation + Modularité Q de Newman).
15. Plus court chemin de counter (BFS/Dijkstra) & Betweenness Centrality (Brandes).
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict, deque
from typing import Any


# ---------------------------------------------------------------------------
# Feature #11 : Graphe orienté pondéré des counters + Export DOT/GraphML
# ---------------------------------------------------------------------------
def build_counter_graph(
    matchups: dict[str, dict[str, dict[str, int]]],
    min_score: int = 4,
    include_reverse_from_low: bool = True,
) -> dict[str, Any]:
    """Construit le graphe orienté pondéré des counter-picks (u -> v : u counter v).

    - Si score(u, v) >= min_score (4 ou 5) : arête u -> v de poids (score - 3).
    - Si include_reverse_from_low et score(u, v) <= 2 : arête v -> u de poids (3 - score).
    """
    nodes: set[str] = set(matchups.keys())
    edges: dict[tuple[str, str], float] = {}

    for champ, data in matchups.items():
        for opp, sc in data["matchups"].items():
            nodes.add(opp)
            if sc >= min_score:
                w = float(sc - 3)
                edges[(champ, opp)] = max(edges.get((champ, opp), 0.0), w)
            elif include_reverse_from_low and sc <= 2:
                w = float(3 - sc)
                edges[(opp, champ)] = max(edges.get((opp, champ), 0.0), w)

    adj: dict[str, dict[str, float]] = {n: {} for n in sorted(nodes)}
    in_adj: dict[str, dict[str, float]] = {n: {} for n in sorted(nodes)}
    for (u, v), w in edges.items():
        adj[u][v] = w
        in_adj[v][u] = w

    return {
        "nodes": sorted(nodes),
        "edges": [{"source": u, "target": v, "weight": w} for (u, v), w in sorted(edges.items())],
        "adj": adj,
        "in_adj": in_adj,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


def export_graph_dot(graph: dict[str, Any], max_edges: int = 80) -> str:
    """Exporte le graphe des counters au format Graphviz DOT."""
    lines = ["digraph LoLCounterNetwork {", '  rankdir=LR;', '  node [shape=box, style=rounded];']
    for e in graph["edges"][:max_edges]:
        style = "bold" if e["weight"] >= 2 else "solid"
        lines.append(f'  "{e["source"]}" -> "{e["target"]}" [weight={int(e["weight"])}, style={style}];')
    lines.append("}")
    return "\n".join(lines)


def export_graph_graphml(graph: dict[str, Any]) -> str:
    """Exporte le graphe des counters au format GraphML standard (Gephi / Cytoscape)."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="w" for="edge" attr.name="weight" attr.type="double"/>',
        '  <graph id="LoLCounters" edgedefault="directed">',
    ]
    for n in graph["nodes"]:
        safe = n.replace("&", "&amp;").replace('"', "&quot;")
        lines.append(f'    <node id="{safe}"/>')
    for idx, e in enumerate(graph["edges"]):
        s = e["source"].replace("&", "&amp;").replace('"', "&quot;")
        t = e["target"].replace("&", "&amp;").replace('"', "&quot;")
        lines.append(
            f'    <edge id="e{idx}" source="{s}" target="{t}"><data key="w">{e["weight"]}</data></edge>'
        )
    lines.extend(["  </graph>", "</graphml>"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Feature #12 : PageRank & Eigenvector Centrality ("Meta Dominance Score")
# ---------------------------------------------------------------------------
def compute_pagerank_dominance(
    graph: dict[str, Any],
    damping: float = 0.85,
    iterations: int = 60,
) -> list[dict[str, Any]]:
    """Calcule le PageRank de domination (les vaincus transfèrent leur prestige à leurs counters).

    Dans le graphe inversé (battu -> counter), battre un champion lui-même dominant
    rapporte beaucoup plus de score de domination que battre un champion faible.
    """
    nodes = graph["nodes"]
    n = len(nodes)
    # Graphe de vote : si u counter v (u -> v), alors v "vote" pour u
    vote_out: dict[str, dict[str, float]] = {x: {} for x in nodes}
    for e in graph["edges"]:
        u, v, w = e["source"], e["target"], e["weight"]
        vote_out[v][u] = w

    pr = {x: 1.0 / n for x in nodes}
    for _ in range(iterations):
        dangling_mass = sum(pr[x] for x in nodes if not vote_out[x])
        new_pr = {x: (1.0 - damping) / n + damping * dangling_mass / n for x in nodes}
        for v in nodes:
            out_w = sum(vote_out[v].values())
            if out_w > 0:
                for u, w in vote_out[v].items():
                    new_pr[u] += damping * pr[v] * (w / out_w)
        pr = new_pr

    # Eigenvector Centrality (Power Iteration sur matrice d'adjacence u -> v)
    ev = {x: 1.0 / math.sqrt(n) for x in nodes}
    for _ in range(iterations):
        next_ev = {}
        for u in nodes:
            next_ev[u] = sum(w * ev[v] for v, w in graph["adj"][u].items()) + 1e-6
        norm = math.sqrt(sum(v * v for v in next_ev.values())) or 1.0
        ev = {u: v / norm for u, v in next_ev.items()}

    ranked = [
        {
            "champion": u,
            "pagerank_dominance": round(pr[u], 5),
            "eigenvector_centrality": round(ev[u], 5),
            "out_counters": len(graph["adj"][u]),
            "in_countered_by": len(graph["in_adj"][u]),
        }
        for u in nodes
    ]
    ranked.sort(key=lambda r: (-r["pagerank_dominance"], r["champion"]))
    return ranked


# ---------------------------------------------------------------------------
# Feature #13 : Détection de cycles Pierre-Feuille-Ciseaux (Intransitivité)
# ---------------------------------------------------------------------------
def detect_rock_paper_scissors_cycles(
    graph: dict[str, Any],
    max_cycles: int = 20,
) -> dict[str, Any]:
    """Détecte les triangles strictement intransitifs A -> B -> C -> A (Pierre-Feuille-Ciseaux)."""
    adj = graph["adj"]
    nodes = graph["nodes"]
    cycles: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for a in nodes:
        for b, w_ab in adj[a].items():
            if b <= a:
                continue
            for c, w_bc in adj[b].items():
                if c <= a or c == b:
                    continue
                if a in adj[c]:
                    w_ca = adj[c][a]
                    key = (a, b, c)
                    if key not in seen:
                        seen.add(key)
                        cycles.append(
                            {
                                "cycle": [a, b, c, a],
                                "strength": round(w_ab + w_bc + w_ca, 2),
                            }
                        )

    cycles.sort(key=lambda x: (-x["strength"], x["cycle"]))
    return {
        "total_3_cycles": len(cycles),
        "is_meta_intransitive": len(cycles) > 0,
        "top_cycles": cycles[:max_cycles],
    }


# ---------------------------------------------------------------------------
# Feature #14 : Détection de communautés (Louvain Phase 1 — Modularité Q)
# ---------------------------------------------------------------------------
def detect_meta_communities(
    graph: dict[str, Any],
    max_iter: int = 30,
) -> dict[str, Any]:
    """Identifie des clusters d'interactions de méta par maximisation gloutonne de la modularité Q (Louvain)."""
    nodes = graph["nodes"]
    # Symétrisation pondérée des arêtes (accentue les hard counters poids 2 -> 4)
    undir: dict[str, dict[str, float]] = {n: defaultdict(float) for n in nodes}
    for e in graph["edges"]:
        u, v, w = e["source"], e["target"], e["weight"] ** 2
        undir[u][v] += w
        undir[v][u] += w

    degrees = {u: sum(undir[u].values()) for u in nodes}
    m2 = sum(degrees.values()) or 1.0

    # Chaque nœud commence dans sa propre communauté
    comm = {u: idx for idx, u in enumerate(nodes)}
    comm_tot = {idx: degrees[u] for idx, u in enumerate(nodes)}

    for _ in range(max_iter):
        moved = False
        for u in nodes:
            if degrees[u] == 0:
                continue
            cur_c = comm[u]
            k_u = degrees[u]

            # Poids des liens de u vers chaque communauté voisine
            nbr_weights: dict[int, float] = defaultdict(float)
            for v, w in undir[u].items():
                if v != u:
                    nbr_weights[comm[v]] += w

            # Retrait temporaire de u de sa communauté courante
            comm_tot[cur_c] -= k_u
            best_c = cur_c
            best_gain = 0.0

            k_u_in_cur = nbr_weights.get(cur_c, 0.0)
            loss_remove = k_u_in_cur - (k_u * comm_tot[cur_c]) / m2

            for cand_c in sorted(nbr_weights.keys()):
                if cand_c == cur_c:
                    continue
                gain_add = nbr_weights[cand_c] - (k_u * comm_tot[cand_c]) / m2
                delta_q = (gain_add - loss_remove) / m2
                if delta_q > best_gain + 1e-9:
                    best_gain = delta_q
                    best_c = cand_c

            comm[u] = best_c
            comm_tot[best_c] += k_u
            if best_c != cur_c:
                moved = True
        if not moved:
            break

    # Calcul exact de la modularité de Newman-Girvan Q
    q = 0.0
    for u in nodes:
        for v in nodes:
            if comm[u] == comm[v]:
                a_uv = undir[u].get(v, 0.0)
                q += a_uv - (degrees[u] * degrees[v]) / m2
    q /= m2

    grouped: dict[int, list[str]] = defaultdict(list)
    for u, lbl in comm.items():
        grouped[lbl].append(u)
    communities = [
        {"community_id": i + 1, "size": len(members), "members": sorted(members)}
        for i, (_, members) in enumerate(
            sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        )
    ]
    return {
        "community_count": len(communities),
        "modularity_q": round(q, 4),
        "communities": communities,
    }


# ---------------------------------------------------------------------------
# Feature #15 : Plus court chemin (Dijkstra) & Betweenness Centrality (Brandes)
# ---------------------------------------------------------------------------
def shortest_counter_chain(
    graph: dict[str, Any],
    source: str,
    target: str,
) -> dict[str, Any]:
    """Trouve la chaîne de domination la plus forte/courte de `source` vers `target` (Dijkstra)."""
    adj = graph["adj"]
    if source not in adj or target not in adj:
        return {"source": source, "target": target, "found": False, "path": [], "cost": None}

    # Coût d'arête = 1 / weight (un hard counter de poids 2 coûte moins cher qu'un soft counter de poids 1)
    dist = {source: 0.0}
    prev: dict[str, str] = {}
    heap: list[tuple[float, str]] = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        if u == target:
            break
        for v, w in adj[u].items():
            cost = 1.0 / max(w, 0.5)
            nd = d + cost
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if target not in dist:
        return {"source": source, "target": target, "found": False, "path": [], "cost": None}

    path = [target]
    cur = target
    while cur != source:
        cur = prev[cur]
        path.append(cur)
    path.reverse()
    return {
        "source": source,
        "target": target,
        "found": True,
        "hops": len(path) - 1,
        "cost": round(dist[target], 3),
        "path": path,
    }


def compute_betweenness_centrality(graph: dict[str, Any], top_n: int = 10) -> list[dict[str, Any]]:
    """Algorithme de Brandes pour la Betweenness Centrality (champions pivots du graphe)."""
    nodes = graph["nodes"]
    adj = graph["adj"]
    cb = {v: 0.0 for v in nodes}

    for s in nodes:
        stack: list[str] = []
        pred: dict[str, list[str]] = {w: [] for w in nodes}
        sigma: dict[str, float] = {w: 0.0 for w in nodes}
        sigma[s] = 1.0
        dist: dict[str, int] = {w: -1 for w in nodes}
        dist[s] = 0
        q: deque[str] = deque([s])

        while q:
            v = q.popleft()
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)

        delta = {v: 0.0 for v in nodes}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]

    n = len(nodes)
    norm = (n - 1) * (n - 2) if n > 2 else 1.0
    ranked = [
        {"champion": u, "betweenness": round(cb[u] / norm, 5)}
        for u in nodes
    ]
    ranked.sort(key=lambda x: (-x["betweenness"], x["champion"]))
    return ranked[:top_n]
