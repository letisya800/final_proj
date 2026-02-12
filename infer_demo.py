"""Run 3 fixed graph QA inference demos with the trained GPT-2 checkpoint."""

import re

import tiktoken
import torch

from gpt_download import download_and_load_gpt2
from generate import (
    generate,
    load_best_checkpoint,
    load_weights_into_gpt,
    text_to_token_ids,
    token_ids_to_text,
)
from model import GPTModel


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


def extract_answer(full_text: str) -> str:
    if "### Answer:\n" in full_text:
        tail = full_text.split("### Answer:\n", 1)[1].strip()
    else:
        tail = full_text.strip()
    parts = tail.split()
    return parts[0].splitlines()[0].strip() if parts else ""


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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    ckpt_path = load_best_checkpoint(model, device, ckpt_dir="graph_runs")
    if ckpt_path is None:
        raise FileNotFoundError("No checkpoint found in graph_runs/.")
    model.eval()

    tok = tiktoken.get_encoding("gpt2")

    examples = [
        {
            "name": "Example 1: Reachability (graph from image - left)",
            "task": "reachability",
            "graph": (
                "N=7\n"
                "0: 1 2\n"
                "1: 0 3\n"
                "2: 0 4\n"
                "3: 1 5\n"
                "4: 2 6\n"
                "5: 3\n"
                "6: 4"
            ),
            "question": "Is there a path from 5 to 6?",
            "gold": "NO",
        },
        {
            "name": "Example 2: Shortest path (graph from image - middle)",
            "task": "shortest_path",
            "graph": (
                "N=9\n"
                "0: 1 4\n"
                "1: 0 2 5\n"
                "2: 1 3 6\n"
                "3: 2 7\n"
                "4: 0 5\n"
                "5: 1 4 6 8\n"
                "6: 2 5 7\n"
                "7: 3 6\n"
                "8: 5"
            ),
            "question": "What is the length of the shortest path from 0 to 8?",
            "gold": "3",
        },
        {
            "name": "Example 3: Reachability (graph from image - right)",
            "task": "reachability",
            "graph": (
                "N=12\n"
                "0: 1\n"
                "1: 0 2\n"
                "2: 1 3\n"
                "3: 2 4\n"
                "4: 3 5\n"
                "5: 4 6\n"
                "6: 5 7\n"
                "7: 6 8\n"
                "8: 7 9\n"
                "9: 8 10\n"
                "10: 9 11\n"
                "11: 10"
            ),
            "question": "Is there a path from 0 to 11?",
            "gold": "YES",
        },
    ]

    for ex in examples:
        prompt = build_prompt(ex["graph"], ex["question"])
        idx = text_to_token_ids(prompt, tok).to(device)
        out = generate(
            model,
            idx,
            max_new_tokens=8,
            context_size=cfg["context_length"],
            temperature=0.0,
            top_k=None,
        )
        full_text = token_ids_to_text(out, tok)
        raw_pred = extract_answer(full_text)

        if ex["task"] == "reachability":
            pred = normalize_reachability(raw_pred)
        else:
            pred = normalize_shortest_path(raw_pred)

        is_correct = pred == ex["gold"]

        print(ex["name"])
        print("Graph:")
        print(ex["graph"])
        print(f"Question: {ex['question']}")
        print(f"Model prediction: {pred}")
        print(f"Gold answer: {ex['gold']}")
        print(f"Correct: {is_correct}")
        print("-" * 50)


if __name__ == "__main__":
    main()
