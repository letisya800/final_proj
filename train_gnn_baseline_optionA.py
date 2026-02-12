"""Minimal PyTorch GCN baseline for reachability YES/NO."""

import argparse
import importlib
import inspect
import json
import random
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


Adjacency = Dict[int, List[int]]
ReachFn = Callable[[Adjacency, int, int], bool]
GraphGenFn = Callable[[int, float, random.Random], Adjacency]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_n_spec(n_spec: str) -> Tuple[int, int]:
    """Parse node count spec as 'k' or 'a-b'."""
    cleaned = n_spec.strip().replace(",", "-")
    if "-" not in cleaned:
        n_val = int(cleaned)
        return n_val, n_val
    parts = [p.strip() for p in cleaned.split("-") if p.strip()]
    if len(parts) != 2:
        raise ValueError("--N must be an int or range like 6-20")
    n_min, n_max = int(parts[0]), int(parts[1])
    if n_min <= 0 or n_max <= 0 or n_min > n_max:
        raise ValueError("Invalid --N range")
    return n_min, n_max


def normalize_adjacency(raw: Any, n: Optional[int] = None) -> Adjacency:
    """Convert multiple graph formats into dict[int, list[int]] adjacency."""
    if isinstance(raw, dict):
        keys = [int(k) for k in raw.keys()]
        inferred_n = (max(keys) + 1) if keys else (n or 0)
        if n is None:
            n = inferred_n
        adj_sets = {i: set() for i in range(n)}
        for u_raw, neigh in raw.items():
            u = int(u_raw)
            if u < 0 or u >= n:
                continue
            for v_raw in neigh:
                v = int(v_raw)
                if 0 <= v < n and v != u:
                    adj_sets[u].add(v)
                    adj_sets[v].add(u)
        return {i: sorted(adj_sets[i]) for i in range(n)}

    if isinstance(raw, (list, tuple)):
        if n is None:
            n = len(raw)

        is_adj_list = len(raw) == n and all(
            isinstance(x, (list, tuple, set)) for x in raw
        )
        if is_adj_list:
            adj_sets = {i: set() for i in range(n)}
            for u, neigh in enumerate(raw):
                for v_raw in neigh:
                    v = int(v_raw)
                    if 0 <= v < n and v != u:
                        adj_sets[u].add(v)
                        adj_sets[v].add(u)
            return {i: sorted(adj_sets[i]) for i in range(n)}

        adj_sets = {i: set() for i in range(n)}
        for e in raw:
            if not isinstance(e, (list, tuple)) or len(e) < 2:
                continue
            u, v = int(e[0]), int(e[1])
            if 0 <= u < n and 0 <= v < n and u != v:
                adj_sets[u].add(v)
                adj_sets[v].add(u)
        return {i: sorted(adj_sets[i]) for i in range(n)}

    raise ValueError("Unsupported adjacency format")


def bfs_reachable(adj: Adjacency, s: int, t: int) -> bool:
    if s == t:
        return True
    seen = {s}
    q = deque([s])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v == t:
                return True
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False


def _interpret_solver_output(raw: Any) -> Optional[bool]:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if raw < 0:
            return False
        return True
    if isinstance(raw, str):
        up = raw.strip().upper()
        if up in {"YES", "TRUE", "REACHABLE", "CONNECTED"}:
            return True
        if up in {"NO", "FALSE", "UNREACHABLE", "NO_PATH"}:
            return False
        if up.isdigit():
            return True
        return None
    if isinstance(raw, dict):
        for key in ("reachable", "is_reachable", "has_path"):
            if key in raw:
                return bool(raw[key])
        if "distance" in raw:
            dist = raw["distance"]
            if isinstance(dist, (int, float)):
                return dist >= 0
    if isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            return False
        return True
    return None


def _try_solver_call(fn: Callable, adj: Adjacency, s: int, t: int) -> Any:
    try:
        return fn(adj, s, t)
    except TypeError:
        pass
    try:
        return fn(s, t, adj)
    except TypeError:
        pass
    try:
        return fn(adj, s, t, True)
    except TypeError:
        pass
    return fn(adj, s)


def discover_reachability_fn() -> ReachFn:
    try:
        solver_mod = importlib.import_module("solver")
    except Exception:
        return bfs_reachable

    preferred_names = [
        "is_reachable",
        "reachability",
        "has_path",
        "bfs_reachability",
        "can_reach",
        "shortest_path_length",
        "shortest_path",
        "bfs",
    ]
    candidate_fns: List[Callable] = []
    for name in preferred_names:
        obj = getattr(solver_mod, name, None)
        if callable(obj):
            candidate_fns.append(obj)
    if not candidate_fns:
        for _, obj in inspect.getmembers(solver_mod, callable):
            candidate_fns.append(obj)

    def _wrapped(adj: Adjacency, s: int, t: int) -> bool:
        for fn in candidate_fns:
            try:
                raw = _try_solver_call(fn, adj, s, t)
            except Exception:
                continue
            interpreted = _interpret_solver_output(raw)
            if interpreted is not None:
                return interpreted
        return bfs_reachable(adj, s, t)

    return _wrapped


def fallback_graph_generator(n: int, p: float, rng: random.Random) -> Adjacency:
    adj_sets = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj_sets[i].add(j)
                adj_sets[j].add(i)
    return {i: sorted(adj_sets[i]) for i in range(n)}


def discover_graph_generator() -> GraphGenFn:
    module_names = ["graph_data_gen_balanced", "graph_data_gen"]
    function_names = [
        "make_random_undirected_graph",
        "make_random_graph",
        "generate_random_graph",
        "generate_graph",
    ]

    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for fn_name in function_names:
            fn = getattr(mod, fn_name, None)
            if not callable(fn):
                continue

            def _wrapped(n: int, p: float, rng: random.Random, fn: Callable = fn) -> Adjacency:
                try:
                    raw = fn(n, p, rng)
                except TypeError:
                    try:
                        raw = fn(n, p)
                    except TypeError:
                        raw = fn(n)
                return normalize_adjacency(raw, n=n)

            return _wrapped

    return fallback_graph_generator


def build_ahat(adj: Adjacency, device: torch.device) -> torch.Tensor:
    n = len(adj)
    a = torch.zeros((n, n), dtype=torch.float32, device=device)
    for u, neigh in adj.items():
        for v in neigh:
            if 0 <= u < n and 0 <= v < n:
                a[u, v] = 1.0
    i_mat = torch.eye(n, dtype=torch.float32, device=device)
    a_tilde = a + i_mat
    deg = a_tilde.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    a_hat = deg_inv_sqrt.unsqueeze(1) * a_tilde * deg_inv_sqrt.unsqueeze(0)
    return a_hat


def build_node_features(
    adj: Adjacency,
    s: int,
    t: int,
    include_degree: bool,
    device: torch.device,
) -> torch.Tensor:
    n = len(adj)
    src = torch.zeros((n, 1), dtype=torch.float32, device=device)
    tgt = torch.zeros((n, 1), dtype=torch.float32, device=device)
    src[s, 0] = 1.0
    tgt[t, 0] = 1.0
    features = [src, tgt]
    if include_degree:
        denom = float(max(1, n - 1))
        deg = torch.tensor(
            [len(adj[i]) / denom for i in range(n)],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)
        features.append(deg)
    return torch.cat(features, dim=1)


class GCNReachability(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, layers: int) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        gcn_layers = []
        prev = in_dim
        for _ in range(layers):
            gcn_layers.append(nn.Linear(prev, hidden_dim, bias=False))
            prev = hidden_dim
        self.gcn_layers = nn.ModuleList(gcn_layers)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, s: int, t: int) -> torch.Tensor:
        h = x
        for layer in self.gcn_layers:
            h = a_hat @ h
            h = layer(h)
            h = F.relu(h)
        h_s = h[s]
        h_t = h[t]
        pair_feat = torch.cat([h_s, h_t, torch.abs(h_s - h_t)], dim=-1)
        logits = self.decoder(pair_feat)
        return logits


def make_split(
    num_samples: int,
    n_min: int,
    n_max: int,
    p: float,
    rng: random.Random,
    graph_gen: GraphGenFn,
    reach_fn: ReachFn,
) -> List[Tuple[Adjacency, int, int, int]]:
    data = []
    for _ in range(num_samples):
        n = rng.randint(n_min, n_max)
        adj = graph_gen(n, p, rng)
        nodes = list(range(n))
        s = rng.choice(nodes)
        t = rng.choice(nodes)
        while n > 1 and t == s:
            t = rng.choice(nodes)
        label = 1 if reach_fn(adj, s, t) else 0
        data.append((adj, s, t, label))
    return data


def evaluate(
    model: nn.Module,
    data: List[Tuple[Adjacency, int, int, int]],
    include_degree: bool,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for adj, s, t, label in data:
            x = build_node_features(adj, s, t, include_degree, device)
            a_hat = build_ahat(adj, device)
            logits = model(x, a_hat, s, t).unsqueeze(0)
            pred = int(torch.argmax(logits, dim=1).item())
            correct += int(pred == label)
    return correct / max(1, len(data))


def train(
    model: nn.Module,
    train_data: List[Tuple[Adjacency, int, int, int]],
    val_data: List[Tuple[Adjacency, int, int, int]],
    include_degree: bool,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> float:
    rng = random.Random(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_data)
        total_loss = 0.0

        for adj, s, t, label in train_data:
            x = build_node_features(adj, s, t, include_degree, device)
            a_hat = build_ahat(adj, device)
            target = torch.tensor([label], dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(x, a_hat, s, t).unsqueeze(0)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())

        mean_loss = total_loss / max(1, len(train_data))
        val_acc = evaluate(model, val_data, include_degree, device)
        print(f"Epoch {epoch:02d} | loss {mean_loss:.4f} | val_acc {val_acc:.4f}")

    return evaluate(model, val_data, include_degree, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal PyTorch GCN baseline for reachability YES/NO"
    )
    parser.add_argument("--num_train", type=int, default=800)
    parser.add_argument("--num_val", type=int, default=200)
    parser.add_argument("--N", type=str, default="6-20")
    parser.add_argument("--p", type=float, default=0.22)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no_degree",
        action="store_true",
        help="Disable normalized degree as extra node feature",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_min, n_max = parse_n_spec(args.N)

    seed_everything(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph_gen = discover_graph_generator()
    reach_fn = discover_reachability_fn()

    train_data = make_split(
        num_samples=args.num_train,
        n_min=n_min,
        n_max=n_max,
        p=args.p,
        rng=rng,
        graph_gen=graph_gen,
        reach_fn=reach_fn,
    )
    val_data = make_split(
        num_samples=args.num_val,
        n_min=n_min,
        n_max=n_max,
        p=args.p,
        rng=rng,
        graph_gen=graph_gen,
        reach_fn=reach_fn,
    )

    include_degree = not args.no_degree
    in_dim = 3 if include_degree else 2

    model = GCNReachability(
        in_dim=in_dim,
        hidden_dim=args.hidden,
        layers=args.layers,
    ).to(device)

    final_val_acc = train(
        model=model,
        train_data=train_data,
        val_data=val_data,
        include_degree=include_degree,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )

    print(f"Final val acc: {final_val_acc:.4f}")

    out_dir = Path("graph_runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gnn_reach_results.json"

    payload = {
        "num_train": args.num_train,
        "num_val": args.num_val,
        "N": args.N,
        "p": args.p,
        "layers": args.layers,
        "hidden": args.hidden,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "include_degree": include_degree,
        "final_val_acc": round(final_val_acc, 6),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path.as_posix()}")


if __name__ == "__main__":
    main()
