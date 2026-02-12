"""Run 3 fixed graph QA demos with Graph Encoder -> Prefix -> GPT-2."""

import re

import tiktoken
import torch

from generate import load_weights_into_gpt
from gpt_download import download_and_load_gpt2
from graph_prefix_model import GraphEncoder, GraphPrefixGPT, PrefixAdapter
from model import GPTModel


def adj_to_text(adj):
    lines = [f"N={len(adj)}"]
    for u in range(len(adj)):
        neigh = " ".join(str(v) for v in adj[u])
        lines.append(f"{u}: {neigh}".rstrip())
    return "\n".join(lines)


def build_prompt(graph_text: str, question: str) -> str:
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


def normalize_reachability(ans: str) -> str:
    token = ans.strip().strip(".,;:")
    up = token.upper()
    if up.startswith("YES"):
        return "YES"
    if up.startswith("NO"):
        return "NO"
    return "NO"


def normalize_shortest_path(ans: str) -> str:
    token = ans.strip().strip(".,;:")
    up = token.upper()
    if up.startswith("NO_PATH"):
        return "NO_PATH"
    if token.isdigit():
        return token
    match = re.search(r"\d+", token)
    if match:
        return match.group(0)
    return "NO_PATH"


@torch.no_grad()
def generate_with_prefix(
    model: GraphPrefixGPT,
    tok,
    prompt: str,
    adj: dict,
    start: int,
    goal: int,
    max_new_tokens: int,
):
    device = next(model.parameters()).device
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits = model(idx, [adj], [len(adj)], [start], [goal])
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    generated = idx[0, -max_new_tokens:].tolist()
    return tok.decode(generated).strip()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = "graph_runs/gpt2_graph_prefix.pth"
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt["gpt_config"]
    prefix_tokens = int(ckpt["prefix_tokens"])
    graph_hidden_dim = int(ckpt.get("graph_hidden_dim", 128))

    gpt = GPTModel(cfg).to(device)
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(gpt, params)

    encoder = GraphEncoder(hidden_dim=graph_hidden_dim).to(device)
    adapter = PrefixAdapter(
        graph_dim=graph_hidden_dim,
        d_model=cfg["emb_dim"],
        prefix_tokens=prefix_tokens,
    ).to(device)
    model = GraphPrefixGPT(gpt, encoder, adapter).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tok = tiktoken.get_encoding("gpt2")

    examples = [
        {
            "name": "Example 1: Reachability (graph from image - left)",
            "task": "reachability",
            "adj": {
                0: [1, 2],
                1: [0, 3],
                2: [0, 4],
                3: [1, 5],
                4: [2, 6],
                5: [3],
                6: [4],
            },
            "start": 5,
            "goal": 6,
            "question": "Is there a path from 5 to 6?",
            "gold": "NO",
        },
        {
            "name": "Example 2: Reachability (graph from image - middle)",
            "task": "reachability",
            "adj": {
                0: [1, 4],
                1: [0, 2, 5],
                2: [1, 3, 6],
                3: [2, 7],
                4: [0, 5],
                5: [1, 4, 6, 8],
                6: [2, 5, 7],
                7: [3, 6],
                8: [5],
            },
            "start": 0,
            "goal": 8,
            "question": "Is there a path from 0 to 8?",
            "gold": "YES",
        },
        {
            "name": "Example 3: Reachability (graph from image - right)",
            "task": "reachability",
            "adj": {
                0: [1],
                1: [0, 2],
                2: [1, 3],
                3: [2, 4],
                4: [3, 5],
                5: [4, 6],
                6: [5, 7],
                7: [6, 8],
                8: [7, 9],
                9: [8, 10],
                10: [9, 11],
                11: [10],
            },
            "start": 0,
            "goal": 11,
            "question": "Is there a path from 0 to 11?",
            "gold": "YES",
        },
    ]

    for ex in examples:
        graph_text = adj_to_text(ex["adj"])
        prompt = build_prompt(graph_text, ex["question"])
        max_new = 1

        raw_pred = generate_with_prefix(
            model=model,
            tok=tok,
            prompt=prompt,
            adj=ex["adj"],
            start=ex["start"],
            goal=ex["goal"],
            max_new_tokens=max_new,
        )

        pred = normalize_reachability(raw_pred)

        is_correct = pred == ex["gold"]

        print(ex["name"])
        print("Graph:")
        print(graph_text)
        print(f"Question: {ex['question']}")
        print(f"Model prediction: {pred}")
        print(f"Gold answer: {ex['gold']}")
        print(f"Correct: {is_correct}")
        print("-" * 50)


if __name__ == "__main__":
    main()
