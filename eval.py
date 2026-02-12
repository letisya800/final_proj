"""Evaluate fine-tuned GPT-2 on graph QA validation set."""

import argparse
import json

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


def parse_val_blocks(path: str):
    """Load validation corpus blocks into (prompt, gold_answer) pairs."""
    text = open(path, "r", encoding="utf-8").read()
    blocks = [b.strip() for b in text.split("-----") if b.strip()]
    samples = []
    for block in blocks:
        idx = block.find("### Answer:")
        if idx == -1:
            continue
        prompt = block[:idx].rstrip() + "\n### Answer:\n"
        answer_tail = block[idx + len("### Answer:") :].strip()
        answer = answer_tail.split()[0] if answer_tail else ""
        samples.append((prompt, answer))
    return samples


def extract_answer(full_text: str) -> str:
    """Extract only the first answer token after the Answer header."""
    if "### Answer:\n" in full_text:
        tail = full_text.split("### Answer:\n", 1)[1].strip()
    else:
        tail = full_text.strip()
    if not tail:
        return ""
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


def evaluate(model, tok, samples, max_new_tokens, context_size):
    """Compute reachability and shortest-path accuracy on prepared samples."""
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
            top_k=None,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_path", default="data_graph/val.txt")
    parser.add_argument("--max_eval", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--ckpt_dir", default="graph_runs")
    args = parser.parse_args()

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

    _, params = download_and_load_gpt2("124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)

    ckpt_path = load_best_checkpoint(model, device, ckpt_dir=args.ckpt_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {args.ckpt_dir}/.")

    model.eval()
    tok = tiktoken.get_encoding("gpt2")

    samples = parse_val_blocks(args.val_path)[: args.max_eval]
    reach_acc, sp_acc = evaluate(
        model,
        tok,
        samples,
        args.max_new_tokens,
        cfg["context_length"],
    )

    print(
        json.dumps(
            {
                "checkpoint": ckpt_path,
                "val_path": args.val_path,
                "num_eval": len(samples),
                "reachability_acc": round(reach_acc, 4),
                "shortest_path_acc": round(sp_acc, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
