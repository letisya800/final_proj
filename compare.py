"""Minimal comparison script: baseline GPT vs prefix-GPT on the same reachability examples.

Run:
    python compare.py

Expected checkpoints:
- graph_runs/gpt2_baseline_reach_fair.pth
- graph_runs/gpt2_graph_prefix.pth
"""

import tiktoken
import torch

from generate import load_weights_into_gpt
from gpt_download import download_and_load_gpt2
from graph_prefix_model import GraphEncoder, GraphPrefixGPT, PrefixAdapter
from model import GPTModel


def build_prompt(graph_text: str, question: str) -> str:
    """Use the same prompt template used in training/inference scripts."""
    rules = (
        "Rules:\n"
        "- For reachability answer exactly YES or NO.\n"
        "- For shortest path length answer an integer or NO_PATH.\n"
        "- Answer with a single token only (no extra words or punctuation).\n"
    )
    return (
        "### Task:\n"
        "Answer the question about the given undirected graph.\n\n"
        "### Graph:\n"
        f"{graph_text}\n\n"
        "### Question:\n"
        f"{question}\n\n"
        "### " + rules + "\n"
        "### Answer:\n"
    )


def normalize_yes_no(text: str) -> str:
    """Normalize raw generation to canonical YES/NO."""
    up = text.strip().upper()
    if up.startswith("YES"):
        return "YES"
    if up.startswith("NO"):
        return "NO"
    return "NO"


def adj_to_text(adj):
    lines = [f"N={len(adj)}"]
    for u in range(len(adj)):
        neigh = " ".join(str(v) for v in adj[u])
        lines.append(f"{u}: {neigh}".rstrip())
    return "\n".join(lines)


@torch.no_grad()
def predict_baseline(model, tok, prompt: str) -> str:
    """Greedy next-token prediction with baseline GPT."""
    device = next(model.parameters()).device
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    logits = model(idx)
    next_id = int(torch.argmax(logits[0, -1]).item())
    return normalize_yes_no(tok.decode([next_id]))


@torch.no_grad()
def predict_prefix(model, tok, prompt: str, adj: dict, start: int, goal: int) -> str:
    """Greedy next-token prediction with graph-prefix GPT."""
    device = next(model.parameters()).device
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    logits = model(idx, [adj], [len(adj)], [start], [goal])
    next_id = int(torch.argmax(logits[0, -1]).item())
    return normalize_yes_no(tok.decode([next_id]))


def load_baseline(device):
    """Load fair baseline checkpoint (no graph encoder)."""
    cfg = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }
    model = GPTModel(cfg).to(device)
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)

    ckpt = torch.load("graph_runs/gpt2_baseline_reach_fair.pth", map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    return model


def load_prefix(device):
    """Load graph-prefix checkpoint."""
    ckpt = torch.load("graph_runs/gpt2_graph_prefix.pth", map_location=device)
    cfg = ckpt["gpt_config"]
    prefix_tokens = int(ckpt["prefix_tokens"])
    graph_hidden = int(ckpt.get("graph_hidden_dim", 128))

    gpt = GPTModel(cfg).to(device)
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(gpt, params)

    encoder = GraphEncoder(hidden_dim=graph_hidden).to(device)
    adapter = PrefixAdapter(graph_dim=graph_hidden, d_model=cfg["emb_dim"], prefix_tokens=prefix_tokens).to(device)
    model = GraphPrefixGPT(gpt, encoder, adapter).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = tiktoken.get_encoding("gpt2")

    baseline = load_baseline(device)
    prefix = load_prefix(device)

    # Keep these examples reachability-only for fair, quick comparison.
    examples = [
        {
            "name": "R1",
            "adj": {0: [1, 2], 1: [0, 3], 2: [0, 4], 3: [1, 5], 4: [2, 6], 5: [3], 6: [4]},
            "start": 5,
            "goal": 6,
            "question": "Is there a path from 5 to 6?",
            "gold": "NO",
        },
        {
            "name": "R2",
            "adj": {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3, 5], 5: [4, 6], 6: [5, 7], 7: [6, 8], 8: [7, 9], 9: [8, 10], 10: [9, 11], 11: [10]},
            "start": 0,
            "goal": 11,
            "question": "Is there a path from 0 to 11?",
            "gold": "YES",
        },
        {
            "name": "R3",
            "adj": {0: [1], 1: [0], 2: [3], 3: [2, 4], 4: [3]},
            "start": 0,
            "goal": 4,
            "question": "Is there a path from 0 to 4?",
            "gold": "NO",
        },
    ]

    print("case | baseline | prefix | gold | base_ok | pref_ok")
    print("-" * 56)
    for ex in examples:
        graph_text = adj_to_text(ex["adj"])
        prompt = build_prompt(graph_text, ex["question"])

        b_pred = predict_baseline(baseline, tok, prompt)
        p_pred = predict_prefix(prefix, tok, prompt, ex["adj"], ex["start"], ex["goal"])

        print(
            f"{ex['name']} | {b_pred:<8} | {p_pred:<6} | {ex['gold']:<4} | "
            f"{str(b_pred == ex['gold']):<7} | {str(p_pred == ex['gold'])}"
        )


if __name__ == "__main__":
    main()
