"""Compute graph dataset statistics and train/val leakage checks."""

"""
Dataset inspection utilities for graph QA corpora.

This script computes graph structure statistics, answer distribution statistics,
and basic train/validation leakage checks.
"""

import json
import re
from collections import Counter, deque
from pathlib import Path


def parse_graph(graph_text: str):
    """Parse graph text (N + adjacency lines) into adjacency dict."""
    lines = graph_text.strip().splitlines()
    n = int(lines[0].split("=")[1])
    adj = {i: [] for i in range(n)}

    for line in lines[1:]:
        node, rest = line.split(":")
        u = int(node.strip())
        if rest.strip():
            for v in rest.strip().split():
                adj[u].append(int(v))
    return adj


def connected_components(adj):
    """Return connected components of an undirected graph."""
    visited = set()
    comps = []

    for u in adj:
        if u in visited:
            continue

        q = deque([u])
        visited.add(u)
        comp = {u}

        while q:
            x = q.popleft()
            for y in adj[x]:
                if y not in visited:
                    visited.add(y)
                    q.append(y)
                    comp.add(y)

        comps.append(comp)

    return comps


def count_edges(adj):
    """Count undirected edges from adjacency lists."""
    return sum(len(v) for v in adj.values()) // 2


def parse_corpus_text(path: str):
    """Parse corpus file into rows with graph_text/question/answer."""
    text = Path(path).read_text(encoding="utf-8")
    blocks = [b.strip() for b in text.split("-----") if b.strip()]

    samples = []
    for b in blocks:
        graph_match = re.search(r"### Graph:\s*(.*?)\n\n### Question:", b, re.S)
        q_match = re.search(r"### Question:\s*(.*?)\n\n###", b, re.S)
        a_match = re.search(r"### Answer:\s*(.*)$", b, re.S)

        if not graph_match or not q_match or not a_match:
            continue

        graph_text = graph_match.group(1).strip()
        question = q_match.group(1).strip()
        answer = a_match.group(1).strip().split()[0] if a_match.group(1).strip() else ""
        samples.append({"graph_text": graph_text, "question": question, "answer": answer})

    return samples


def compute_graph_stats(rows):
    """Compute connectivity and size statistics over unique graphs."""
    seen_graphs = {}
    comp_counts = []
    comp_size_hist = Counter()
    node_counts = []
    edge_counts = []

    for r in rows:
        gtxt = r["graph_text"]

        if gtxt not in seen_graphs:
            adj = parse_graph(gtxt)
            comps = connected_components(adj)

            seen_graphs[gtxt] = comps
            comp_counts.append(len(comps))
            node_counts.append(len(adj))
            edge_counts.append(count_edges(adj))

            for c in comps:
                comp_size_hist[len(c)] += 1

    return {
        "seen_graphs": seen_graphs,
        "comp_counts": comp_counts,
        "comp_size_hist": comp_size_hist,
        "node_counts": node_counts,
        "edge_counts": edge_counts,
    }


def compute_answer_stats(rows):
    """Compute label histograms for reachability and shortest path answers."""
    reach_answers = Counter()
    sp_answers = Counter()
    path_len_hist = Counter()

    for r in rows:
        ans = str(r["answer"]).strip()

        if ans in ("YES", "NO"):
            reach_answers[ans] += 1
        else:
            sp_answers[ans] += 1
            if ans.isdigit():
                path_len_hist[int(ans)] += 1

    return reach_answers, sp_answers, path_len_hist


def summarize_answer_balance(reach_answers, sp_answers, path_len_hist, label):
    """Print answer distribution summary for a split."""
    print(f"\n===== Answer statistics ({label}) =====")

    total_reach = sum(reach_answers.values())
    total_sp = sum(sp_answers.values())

    print("\nReachability answers:")
    for k, v in reach_answers.items():
        frac = v / total_reach if total_reach else 0
        print(f"{k}: {v} ({frac:.3f})")

    print("\nShortest-path answers (including NO_PATH):")
    for k, v in sp_answers.items():
        frac = v / total_sp if total_sp else 0
        print(f"{k}: {v} ({frac:.3f})")

    print("\nShortest-path length distribution (numeric only):")
    for k, v in sorted(path_len_hist.items()):
        frac = v / total_sp if total_sp else 0
        print(f"{k}: {v} ({frac:.3f})")


def summarize_graphs(graph_stats, label):
    """Print graph-level summary for a split."""
    comp_counts = graph_stats["comp_counts"]
    comp_size_hist = graph_stats["comp_size_hist"]
    node_counts = graph_stats["node_counts"]
    edge_counts = graph_stats["edge_counts"]

    if not comp_counts:
        print(f"\n===== Graph statistics ({label}) =====")
        print("No graphs found.")
        return

    total_graphs = len(comp_counts)
    connected = sum(1 for c in comp_counts if c == 1)
    disconnected = total_graphs - connected

    print(f"\n===== Graph statistics ({label}) =====")

    print("\nGraph connectivity:")
    print("Total graphs:", total_graphs)
    print("Connected graphs:", connected)
    print("Disconnected graphs:", disconnected)
    print("Fraction connected:", connected / total_graphs)

    print("\nConnected components per graph:")
    print("Min:", min(comp_counts))
    print("Max:", max(comp_counts))
    print("Avg:", sum(comp_counts) / total_graphs)

    print("\nComponent size histogram:")
    for k in sorted(comp_size_hist):
        print(f"{k}: {comp_size_hist[k]}")

    print("\nGraph size:")
    print("Avg nodes:", sum(node_counts) / total_graphs)
    print("Avg edges:", sum(edge_counts) / total_graphs)


def check_train_val_leakage(raw_rows, train_rows, val_rows):
    """Check graph overlap between train and validation splits."""
    raw_graph_ids = {}
    for r in raw_rows:
        gid = r.get("graph_id")
        if gid is not None:
            raw_graph_ids[r["graph_text"]] = gid

    train_graphs = {r["graph_text"] for r in train_rows}
    val_graphs = {r["graph_text"] for r in val_rows}

    overlap_graphs = train_graphs.intersection(val_graphs)
    if overlap_graphs:
        print("\n===== Train/val leakage =====")
        print("Overlap detected by graph_text:", len(overlap_graphs))

    if raw_graph_ids:
        train_ids = {raw_graph_ids[g] for g in train_graphs if g in raw_graph_ids}
        val_ids = {raw_graph_ids[g] for g in val_graphs if g in raw_graph_ids}
        id_overlap = train_ids.intersection(val_ids)
        if id_overlap:
            print("\n===== Train/val leakage =====")
            print("Overlap detected by graph_id:", len(id_overlap))
        else:
            print("\n===== Train/val leakage =====")
            print("No overlap detected by graph_id.")
    else:
        print("\n===== Train/val leakage =====")
        print("No graph_id in raw.jsonl; checked overlap by graph_text only.")


def main():
    """Load data files, compute stats, and print reports."""
    raw_path = "data_graph/raw.jsonl"
    train_path = "data_graph/train.txt"
    val_path = "data_graph/val.txt"

    with open(raw_path, "r", encoding="utf-8") as f:
        raw_rows = [json.loads(line) for line in f]

    train_rows = parse_corpus_text(train_path) if Path(train_path).exists() else []
    val_rows = parse_corpus_text(val_path) if Path(val_path).exists() else []

    raw_graph_stats = compute_graph_stats(raw_rows)
    train_graph_stats = compute_graph_stats(train_rows)
    val_graph_stats = compute_graph_stats(val_rows)

    raw_reach, raw_sp, raw_len = compute_answer_stats(raw_rows)
    train_reach, train_sp, train_len = compute_answer_stats(train_rows)
    val_reach, val_sp, val_len = compute_answer_stats(val_rows)

    summarize_graphs(raw_graph_stats, "raw.jsonl")
    summarize_graphs(train_graph_stats, "train.txt")
    summarize_graphs(val_graph_stats, "val.txt")

    summarize_answer_balance(raw_reach, raw_sp, raw_len, "raw.jsonl")
    summarize_answer_balance(train_reach, train_sp, train_len, "train.txt")
    summarize_answer_balance(val_reach, val_sp, val_len, "val.txt")

    check_train_val_leakage(raw_rows, train_rows, val_rows)


if __name__ == "__main__":
    main()

