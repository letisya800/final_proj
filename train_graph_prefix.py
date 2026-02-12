"""Train Graph Encoder -> Prefix -> GPT-2 (reachability only)."""

import argparse
import json
import os
import random
from typing import Dict, List, Optional

import tiktoken
import torch
import torch.nn.functional as F

from gpt_download import download_and_load_gpt2
from generate import load_weights_into_gpt
from graph_prefix_model import GraphEncoder, GraphPrefixGPT, PrefixAdapter
from model import GPTModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def edges_to_adj(n_nodes: int, edges: List[List[int]]) -> Dict[int, List[int]]:
    adj = {i: set() for i in range(n_nodes)}
    for e in edges:
        if len(e) < 2:
            continue
        u, v = int(e[0]), int(e[1])
        if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
            adj[u].add(v)
            adj[v].add(u)
    return {i: sorted(adj[i]) for i in range(n_nodes)}


def adj_to_text(adj: Dict[int, List[int]]) -> str:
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


def load_reachability_rows(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            task = str(item.get("task", "")).strip().lower()
            label = str(item.get("label", "")).strip().upper()
            if task == "reachability" and label in {"YES", "NO"}:
                rows.append(item)
    return rows


def prepare_sample(row: dict, tok, prefix_tokens: int, context_length: int) -> Optional[dict]:
    n_nodes = int(row["n_nodes"])
    start = int(row["start"])
    goal = int(row["goal"])
    label = str(row["label"]).strip().upper()
    adj = edges_to_adj(n_nodes, row["edges"])

    graph_text = adj_to_text(adj)
    question = f"Is there a path from {start} to {goal}?"
    prompt = build_prompt(graph_text, question)

    prompt_ids = tok.encode(prompt)
    answer_ids = tok.encode(label)
    full_ids = prompt_ids + answer_ids
    if len(full_ids) < 2:
        return None

    input_ids = torch.tensor(full_ids[:-1], dtype=torch.long)
    target_ids = torch.tensor(full_ids[1:], dtype=torch.long)
    if input_ids.numel() + prefix_tokens > context_length:
        return None

    # Answer-only mask on shifted targets.
    mask = torch.zeros_like(target_ids, dtype=torch.bool)
    start_pos = max(0, len(prompt_ids) - 1)
    end_pos = min(mask.numel(), start_pos + len(answer_ids))
    if end_pos > start_pos:
        mask[start_pos:end_pos] = True
    if not mask.any():
        return None

    return {
        "adj": adj,
        "n_nodes": n_nodes,
        "start": start,
        "goal": goal,
        "label": label,
        "prompt": prompt,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "target_mask": mask,
    }


def normalize_yes_no(token_text: str) -> str:
    up = token_text.strip().upper()
    if up.startswith("YES"):
        return "YES"
    if up.startswith("NO"):
        return "NO"
    return "NO"


@torch.no_grad()
def eval_reach_acc(model, rows, tok, device, prefix_tokens, context_length) -> float:
    model.eval()
    correct = 0
    total = 0
    for row in rows:
        ex = prepare_sample(row, tok, prefix_tokens, context_length)
        if ex is None:
            continue
        idx = torch.tensor([tok.encode(ex["prompt"])], dtype=torch.long, device=device)
        logits = model(
            idx,
            [ex["adj"]],
            [ex["n_nodes"]],
            [ex["start"]],
            [ex["goal"]],
        )
        next_id = int(torch.argmax(logits[0, -1]).item())
        pred = normalize_yes_no(tok.decode([next_id]))
        total += 1
        correct += int(pred == ex["label"])
    return correct / max(1, total)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--prefix_tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--freeze_gpt", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = tiktoken.get_encoding("gpt2")

    cfg = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }

    gpt = GPTModel(cfg).to(device)
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(gpt, params)

    graph_hidden = 128
    encoder = GraphEncoder(hidden_dim=graph_hidden).to(device)
    adapter = PrefixAdapter(
        graph_dim=graph_hidden,
        d_model=cfg["emb_dim"],
        prefix_tokens=args.prefix_tokens,
    ).to(device)
    model = GraphPrefixGPT(gpt, encoder, adapter).to(device)

    if args.freeze_gpt:
        for p in model.gpt.parameters():
            p.requires_grad = False

    train_rows = load_reachability_rows("data_gnn/train.jsonl")
    val_rows = load_reachability_rows("data_gnn/val.jsonl")

    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optim_params, lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_rows)
        total_loss = 0.0
        used = 0

        for row in train_rows:
            ex = prepare_sample(row, tok, args.prefix_tokens, cfg["context_length"])
            if ex is None:
                continue

            idx = ex["input_ids"].unsqueeze(0).to(device)
            targets = ex["target_ids"].to(device)
            mask = ex["target_mask"].to(device)

            logits = model(
                idx,
                [ex["adj"]],
                [ex["n_nodes"]],
                [ex["start"]],
                [ex["goal"]],
            ).squeeze(0)
            per_token = F.cross_entropy(logits, targets, reduction="none")
            loss = per_token[mask].mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            used += 1

        avg_loss = total_loss / max(1, used)
        val_acc = eval_reach_acc(
            model,
            val_rows,
            tok,
            device,
            args.prefix_tokens,
            cfg["context_length"],
        )
        print(f"Epoch {epoch:02d} | loss {avg_loss:.4f} | val_acc {val_acc:.4f}")

    os.makedirs("graph_runs", exist_ok=True)
    out_path = "graph_runs/gpt2_graph_prefix.pth"
    torch.save(
        {
            "gpt_config": cfg,
            "prefix_tokens": args.prefix_tokens,
            "graph_hidden_dim": graph_hidden,
            "freeze_gpt": bool(args.freeze_gpt),
            "state_dict": model.state_dict(),
        },
        out_path,
    )
    print(f"Saved checkpoint to: {out_path}")


if __name__ == "__main__":
    main()
