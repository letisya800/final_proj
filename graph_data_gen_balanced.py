"""Generate balanced undirected-graph QA samples (reachability + shortest path)."""

"""
Balanced graph QA data generator.

This script creates random undirected graphs and generates both:
- reachability questions (YES/NO)
- shortest-path questions (integer or NO_PATH)
with configurable balance controls.
"""

import json
import random
from collections import deque, defaultdict
from pathlib import Path


def make_random_undirected_graph(n: int, p: float, rng: random.Random):
    """Generate an undirected Erdֵ‘s-Rֳ©nyi graph as adjacency lists."""
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj[i].add(j)
                adj[j].add(i)
    return {k: sorted(v) for k, v in adj.items()}


def adj_to_text(adj):
    """Convert adjacency dict to project text format."""
    lines = [f"N={len(adj)}"]
    for u in sorted(adj.keys()):
        neigh = " ".join(str(v) for v in adj[u])
        lines.append(f"{u}: {neigh}".rstrip())
    return "\n".join(lines)


def connected_components(adj):
    """Compute connected components using BFS."""
    n = len(adj)
    seen = set()
    comps = []
    for s in range(n):
        if s in seen:
            continue
        q = deque([s])
        seen.add(s)
        comp = [s]
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
                    comp.append(v)
        comps.append(comp)
    return comps


def all_pairs_distances_by_bucket(adj):
    """
    Returns:
      dist_buckets[d] = list of (s,t) pairs with shortest path length d
    Only includes reachable pairs with d>=1 (and also keeps d=0 separately via (i,i)).
    """
    n = len(adj)
    dist_buckets = defaultdict(list)

    for s in range(n):
        q = deque([s])
        dist = {s: 0}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)

        for t, d in dist.items():
            if t == s:
                continue
            dist_buckets[d].append((s, t))

    return dist_buckets


def pick_pair_same_component(comps, rng):
    comp = rng.choice(comps)
    if len(comp) == 1:
        # fallback: if singleton, still YES only with s=t (but reachability question usually allows that)
        s = t = comp[0]
        return s, t
    s = rng.choice(comp)
    t = rng.choice(comp)
    return s, t


def pick_pair_diff_components(comps, rng):
    if len(comps) < 2:
        return None
    c1, c2 = rng.sample(comps, 2)
    s = rng.choice(c1)
    t = rng.choice(c2)
    return s, t


def sample_reachability_question(adj, comps, rng, force_yes: bool):
    n = len(adj)
    if force_yes:
        s, t = pick_pair_same_component(comps, rng)
        ans = "YES"
    else:
        pair = pick_pair_diff_components(comps, rng)
        if pair is None:
            # graph fully connected -> can't make NO; fallback to YES
            s = rng.randrange(n)
            t = rng.randrange(n)
            ans = "YES"
        else:
            s, t = pair
            ans = "NO"
    q = f"Is there a path from {s} to {t}?"
    return q, ans


def sample_shortest_path_question(adj, comps, dist_buckets, rng, target_kind: str):
    """
    target_kind can be: "NO_PATH", "0", "1", "2", "3", "4", "5", "6+"
    """
    n = len(adj)

    # NO_PATH means pick nodes from different components
    if target_kind == "NO_PATH":
        pair = pick_pair_diff_components(comps, rng)
        if pair is None:
            # connected graph -> cannot create NO_PATH; fallback to a small distance
            target_kind = "2"

    if target_kind == "NO_PATH":
        s, t = pair
        ans = "NO_PATH"
        q = f"What is the length of the shortest path from {s} to {t}?"
        return q, ans

    if target_kind == "0":
        s = rng.randrange(n)
        t = s
        ans = "0"
        q = f"What is the length of the shortest path from {s} to {t}?"
        return q, ans

    # reachable distances
    if target_kind == "6+":
        # gather all pairs with d>=6
        candidates = []
        for d, pairs in dist_buckets.items():
            if d >= 6:
                candidates.extend(pairs)
        if not candidates:
            # fallback to 5 or 4 if not available
            target_kind = "5"

        else:
            s, t = rng.choice(candidates)
            # exact distance = compute from bucket index by searching; but we already chose from bucket
            # We don't store d here, so find it quickly: pick the bucket that contains (s,t) is expensive.
            # Instead: choose from buckets directly:
            # We'll redo with bucket-direct choice:
            pass

    # bucket-direct selection
    def pick_from_exact_d(d):
        pairs = dist_buckets.get(d, [])
        if not pairs:
            return None
        return rng.choice(pairs), str(d)

    if target_kind.endswith("+"):
        # handled later (see below)
        pass

    # exact 1..5
    if target_kind in {"1", "2", "3", "4", "5"}:
        d = int(target_kind)
        picked = pick_from_exact_d(d)
        if picked is None:
            # fallback: choose nearest available distance among 1..5
            for dd in [2, 3, 1, 4, 5]:
                picked = pick_from_exact_d(dd)
                if picked is not None:
                    break
            if picked is None:
                # ultimate fallback: s=t
                s = rng.randrange(n)
                t = s
                ans = "0"
                q = f"What is the length of the shortest path from {s} to {t}?"
                return q, ans

        (s, t), ans = picked
        q = f"What is the length of the shortest path from {s} to {t}?"
        return q, ans

    if target_kind == "6+":
        # choose d>=6 directly
        long_ds = [d for d in dist_buckets.keys() if d >= 6 and len(dist_buckets[d]) > 0]
        if not long_ds:
            # fallback
            return sample_shortest_path_question(adj, comps, dist_buckets, rng, "5")
        d = rng.choice(long_ds)
        s, t = rng.choice(dist_buckets[d])
        ans = str(d)
        q = f"What is the length of the shortest path from {s} to {t}?"
        return q, ans

    # default fallback
    return sample_shortest_path_question(adj, comps, dist_buckets, rng, "2")


def build_reachability_pairs(comps, n):
    yes_pairs = []
    for comp in comps:
        if len(comp) < 2:
            continue
        for s in comp:
            for t in comp:
                if s != t:
                    yes_pairs.append((s, t))

    no_pairs = []
    if len(comps) >= 2:
        for i, c1 in enumerate(comps):
            for j, c2 in enumerate(comps):
                if i == j:
                    continue
                for s in c1:
                    for t in c2:
                        no_pairs.append((s, t))

    # If a graph is fully connected (no NO pairs), or fully disconnected (no YES pairs),
    # we will fall back to whatever is available later.
    if not yes_pairs:
        yes_pairs = [(i, i) for i in range(n)]

    return yes_pairs, no_pairs


def build_shortest_path_buckets(n, no_path_pairs, dist_buckets):
    buckets = {
        "NO_PATH": [(s, t, None) for (s, t) in no_path_pairs],
        "0": [(i, i, 0) for i in range(n)],
        "1": [],
        "2": [],
        "3": [],
        "4": [],
        "5": [],
        "6+": []
    }

    for d, pairs in dist_buckets.items():
        if d >= 6:
            for s, t in pairs:
                buckets["6+"].append((s, t, d))
        elif 1 <= d <= 5:
            for s, t in pairs:
                buckets[str(d)].append((s, t, d))

    return buckets


def allocate_counts(keys, weights, total):
    total_weight = sum(weights[k] for k in keys)
    if total_weight <= 0:
        return {k: 0 for k in keys}

    raw = {k: total * (weights[k] / total_weight) for k in keys}
    counts = {k: int(raw[k]) for k in keys}
    remainder = total - sum(counts.values())

    if remainder > 0:
        frac_order = sorted(keys, key=lambda k: (raw[k] - counts[k]), reverse=True)
        for k in frac_order:
            if remainder <= 0:
                break
            counts[k] += 1
            remainder -= 1

    return counts


def sample_from_buckets(buckets, target_counts, rng):
    selected = []
    remaining_pool = []
    shortfall = 0

    for kind, items in buckets.items():
        items = list(items)
        rng.shuffle(items)
        take = min(target_counts.get(kind, 0), len(items))
        if take > 0:
            selected.extend([(kind, items[i]) for i in range(take)])
        if take < len(items):
            remaining_pool.extend([(kind, items[i]) for i in range(take, len(items))])
        shortfall += max(0, target_counts.get(kind, 0) - take)

    if shortfall > 0 and remaining_pool:
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[:shortfall])

    return selected


def graph_diameter_if_connected(adj):
    comps = connected_components(adj)
    if len(comps) != 1:
        return None
    dist_buckets = all_pairs_distances_by_bucket(adj)
    if not dist_buckets:
        return 0
    return max(dist_buckets.keys())


def make_examples_for_graph_balanced(
    adj,
    graph_id: int,
    num_queries: int,
    rng: random.Random,
    reach_frac_connected: float = 0.10,
    reach_frac_disconnected: float = 0.70,
    reach_yes_frac_disconnected: float = 0.45,
    sp_no_path_frac: float = 0.12
):
    graph_text = adj_to_text(adj)
    comps = connected_components(adj)
    dist_buckets = all_pairs_distances_by_bucket(adj)

    # Reachability mix: connected graphs contribute fewer reachability questions
    # to avoid skewing YES/NO, while disconnected graphs skew slightly toward NO.
    is_connected = (len(comps) == 1)
    reach_frac = reach_frac_connected if is_connected else reach_frac_disconnected
    reach_yes_frac = 1.0 if is_connected else reach_yes_frac_disconnected

    reach_count = int(round(num_queries * reach_frac))
    sp_count = num_queries - reach_count

    # Build reachability pools
    yes_pairs, no_pairs = build_reachability_pairs(comps, len(adj))
    reach_targets = {
        "YES": int(round(reach_count * reach_yes_frac)),
        "NO": reach_count - int(round(reach_count * reach_yes_frac))
    }
    reach_buckets = {
        "YES": yes_pairs,
        "NO": no_pairs
    }

    # Build shortest-path pools
    sp_buckets = build_shortest_path_buckets(len(adj), no_pairs, dist_buckets)
    sp_keys = ["NO_PATH", "0", "1", "2", "3", "4", "5", "6+"]
    sp_weights = {
        "0": 1,
        "1": 1,
        "2": 1,
        "3": 2,
        "4": 2,
        "5": 2,
        "6+": 2
    }
    # Try to reserve a fraction of shortest-path queries for NO_PATH.
    desired_no_path = int(round(sp_count * sp_no_path_frac))
    available_no_path = len(sp_buckets.get("NO_PATH", []))
    no_path_count = min(desired_no_path, available_no_path)

    remaining_sp = sp_count - no_path_count
    sp_targets = allocate_counts(list(sp_weights.keys()), sp_weights, remaining_sp)
    sp_targets["NO_PATH"] = no_path_count

    rows = []

    # Sample reachability (balance within what the graph can provide)
    if not no_pairs:
        reach_targets["NO"] = 0
        reach_targets["YES"] = reach_count

    reach_samples = sample_from_buckets(reach_buckets, reach_targets, rng)
    for kind, (s, t) in reach_samples:
        ans = "YES" if kind == "YES" else "NO"
        q = f"Is there a path from {s} to {t}?"
        rows.append({
            "graph_id": graph_id,
            "graph_text": graph_text,
            "question": q,
            "answer": ans
        })

    # Sample shortest-path
    sp_samples = sample_from_buckets(sp_buckets, sp_targets, rng)
    for kind, (s, t, d) in sp_samples:
        q = f"What is the length of the shortest path from {s} to {t}?"
        ans = "NO_PATH" if kind == "NO_PATH" else str(d)
        rows.append({
            "graph_id": graph_id,
            "graph_text": graph_text,
            "question": q,
            "answer": ans
        })

    # If we still have fewer than num_queries due to empty pools, fill from reachability YES.
    while len(rows) < num_queries and yes_pairs:
        s, t = rng.choice(yes_pairs)
        q = f"Is there a path from {s} to {t}?"
        rows.append({
            "graph_id": graph_id,
            "graph_text": graph_text,
            "question": q,
            "answer": "YES"
        })

    # Shuffle to mix question types
    rng.shuffle(rows)

    return rows


def main(
    out_path="data_graph/raw.jsonl",
    seed=0,
    num_graphs=2500,
    n_min=8,
    n_max=18,
    p_min=0.12,
    p_max=0.30,
    queries_per_graph=8,
    # Graph mix controls
    connected_target_frac=0.4,
    connected_long_frac=0.3,
    # Reachability mix controls (to balance YES/NO overall)
    reach_frac_connected=0.10,
    reach_frac_disconnected=0.70,
    reach_yes_frac_disconnected=0.45,
    # Shortest-path mix controls
    sp_no_path_frac=0.12,
    # Density ranges
    p_dense_min=0.18,
    p_dense_max=0.30,
    p_mid_min=0.10,
    p_mid_max=0.18,
    p_sparse_min=0.06,
    p_sparse_max=0.12
):
    rng = random.Random(seed)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    max_attempts = num_graphs * 80
    attempts = 0
    gid = 0

    target_connected = int(round(num_graphs * connected_target_frac))
    target_connected_long = int(round(num_graphs * connected_long_frac))
    if target_connected_long > target_connected:
        target_connected_long = target_connected

    made_connected = 0
    made_connected_long = 0

    with open(out_path, "w", encoding="utf-8") as f:
        while gid < num_graphs:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Failed to generate {num_graphs} graphs after {attempts} attempts. "
                    "Consider loosening constraints or adjusting p ranges."
                )

            n = rng.randint(n_min, n_max)

            want_connected = made_connected < target_connected
            want_connected_long = made_connected_long < target_connected_long

            if want_connected_long:
                p = rng.uniform(p_sparse_min, p_mid_max)
            elif want_connected:
                p = rng.uniform(p_mid_min, p_dense_max)
            else:
                p = rng.uniform(p_sparse_min, p_mid_max)

            adj = make_random_undirected_graph(n, p, rng)
            comps = connected_components(adj)
            is_connected = len(comps) == 1

            if want_connected_long:
                if not is_connected:
                    continue
                diameter = graph_diameter_if_connected(adj)
                if diameter is None or diameter < 3:
                    continue
                if diameter > 6:
                    continue
                made_connected_long += 1
                made_connected += 1
            elif want_connected:
                if not is_connected:
                    continue
                made_connected += 1
            else:
                if is_connected:
                    continue
                if len(comps) > 5:
                    continue

            exs = make_examples_for_graph_balanced(
                adj,
                graph_id=gid,
                num_queries=queries_per_graph,
                rng=rng,
                reach_frac_connected=reach_frac_connected,
                reach_frac_disconnected=reach_frac_disconnected,
                reach_yes_frac_disconnected=reach_yes_frac_disconnected,
                sp_no_path_frac=sp_no_path_frac
            )

            for ex in exs:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            gid += 1

    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

