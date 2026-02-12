"""Run inference and validation metrics for graph QA with fine-tuned GPT-2."""

"""
Inference and quick evaluation script for graph QA using fine-tuned GPT-2.

It loads GPT-2 base weights, applies the best checkpoint from graph_runs/,
runs a few demo prompts, and reports validation accuracy.
"""

import argparse
import json
import torch
import tiktoken

from model import GPTModel
from generate import (
    generate,
    text_to_token_ids,
    token_ids_to_text,
    load_best_checkpoint
)
from gpt_download import download_and_load_gpt2
from generate import load_weights_into_gpt


def build_prompt(graph_text: str, question: str) -> str:
    """Build the prompt template used for graph question answering."""
    rules = (
        "Rules:\n"
        "- For reachability answer exactly YES or NO.\n"
        "- For shortest path length answer an integer or NO_PATH.\n"
        "- Answer with a single token/field only.\n"
    )
    return (
        "### Graph:\n"
        f"{graph_text}\n\n"
        "### Question:\n"
        f"{question}\n\n"
        "### " + rules + "\n"
        "### Answer:\n"
    )


def extract_answer(full_text: str) -> str:
    """Extract the first answer token after the Answer header."""
    if "### Answer:\n" in full_text:
        tail = full_text.split("### Answer:\n", 1)[1].strip()
    else:
        tail = full_text.strip()
    # first token/field only
    return tail.split()[0].splitlines()[0].strip()

def normalize_answer(ans: str) -> str:
    """Normalize predictions to YES/NO/NO_PATH or numeric tokens."""
    ans = ans.strip()
    if not ans:
        return ans
    token = ans.split()[0].strip().strip(".,;:")
    up = token.upper()
    if up in {"YES", "NO", "NO_PATH"}:
        return up
    if token.isdigit():
        return token
    return token

def parse_val_blocks(path: str):
    """Load validation corpus blocks into (prompt, gold_answer) pairs."""
    text = open(path, "r", encoding="utf-8").read()
    blocks = [b.strip() for b in text.split("-----") if b.strip()]
    samples = []
    for b in blocks:
        idx = b.find("### Answer:")
        if idx == -1:
            continue
        prompt = b[:idx].rstrip() + "\n### Answer:\n"
        answer = b[idx + len("### Answer:"):].strip().split()[0] if b[idx + len("### Answer:"):].strip() else ""
        samples.append((prompt, answer))
    return samples

def evaluate(model, tok, samples, max_new_tokens, context_size):
    """Evaluate reachability and shortest-path accuracy on given samples."""
    reach_total = 0
    reach_correct = 0
    sp_total = 0
    sp_correct = 0

    for prompt, gold in samples:
        idx = text_to_token_ids(prompt, tok).to(next(model.parameters()).device)
        out = generate(
            model,
            idx,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
            temperature=0.0,
            top_k=None
        )
        text = token_ids_to_text(out, tok)
        pred = normalize_answer(extract_answer(text))
        gold_n = normalize_answer(gold)

        if gold_n in {"YES", "NO"}:
            reach_total += 1
            if pred == gold_n:
                reach_correct += 1
        else:
            sp_total += 1
            if pred == gold_n:
                sp_correct += 1

    reach_acc = reach_correct / reach_total if reach_total else 0.0
    sp_acc = sp_correct / sp_total if sp_total else 0.0
    return reach_acc, sp_acc


def main():
    """Load model/checkpoint, run demos, then print validation metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_path", default="data_graph/val.txt")
    parser.add_argument("--max_eval", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.0,
        "qkv_bias": True
    }

    model = GPTModel(GPT_CONFIG_124M).to(device)

    # load pretrained then load finetuned checkpoint
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)

    ckpt_path = load_best_checkpoint(model, device, ckpt_dir="graph_runs")
    if ckpt_path is None:
        raise FileNotFoundError("No checkpoint found in graph_runs/.")
    print("Loaded checkpoint:", ckpt_path)
    model.eval()

    tok = tiktoken.get_encoding("gpt2")

    # Demo queries
    demos = [
        ("N=6\n0: 1 3\n1: 0 2\n2: 1\n3: 0 4\n4: 3 5\n5: 4",
         "Is there a path from 2 to 5?"),
        ("N=6\n0: 1 3\n1: 0 2\n2: 1\n3: 0 4\n4: 3 5\n5: 4",
         "What is the length of the shortest path from 2 to 5?")
    ]

    for graph_text, question in demos:
        prompt = build_prompt(graph_text, question)
        idx = text_to_token_ids(prompt, tok).to(device)
        out = generate(
            model,
            idx,
            max_new_tokens=args.max_new_tokens,
            context_size=GPT_CONFIG_124M["context_length"],
            temperature=0.0,
            top_k=None
        )
        text = token_ids_to_text(out, tok)
        ans = normalize_answer(extract_answer(text))
        print(json.dumps({
            "graph": graph_text,
            "question": question,
            "prediction": ans
        }))

    # Validation accuracy
    samples = parse_val_blocks(args.val_path)[: args.max_eval]
    reach_acc, sp_acc = evaluate(model, tok, samples, args.max_new_tokens, GPT_CONFIG_124M["context_length"])
    print(json.dumps({
        "val_path": args.val_path,
        "num_eval": len(samples),
        "reachability_acc": round(reach_acc, 4),
        "shortest_path_acc": round(sp_acc, 4)
    }))


if __name__ == "__main__":
    main()

