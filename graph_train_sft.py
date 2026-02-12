"""Fine-tune GPT-2 on graph QA prompts and save best checkpoints."""

"""
Supervised fine-tuning for graph QA on top of GPT-2 124M.

The script loads pretrained GPT-2 weights, trains on graph prompt/answer
text, tracks task-specific metrics, and saves checkpoints to graph_runs/.
"""

import re
import random
import os
import csv
import torch
import tiktoken
import matplotlib.pyplot as plt

from model import GPTModel
from dataset import create_dataloader_v1
from gpt_download import download_and_load_gpt2
from generate import load_weights_into_gpt  # reuse your proven loader

from train import (
    train_model_simple,
    plot_losses,
    text_to_token_ids,
    token_ids_to_text,
    generate_text_simple,
    set_seed
)

def parse_corpus_blocks(path: str):
    """Parse train/val corpus blocks into (prompt, gold_answer) pairs."""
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

def normalize_answer(ans: str):
    """Normalize answers to canonical labels/tokens for fair comparison."""
    ans = ans.strip()
    if not ans:
        return ans
    ans = ans.replace("\n", " ").strip()
    token = ans.split()[0].strip().strip(".,;:")
    if token.upper() in {"YES", "NO", "NO_PATH"}:
        return token.upper()
    if token.isdigit():
        return token
    return token

def evaluate_graph_metrics(model, tokenizer, samples, device, max_new_tokens=8):
    """Evaluate reachability and shortest-path accuracy on a sample set."""
    model.eval()
    reach_total = 0
    reach_correct = 0
    sp_total = 0
    sp_correct = 0

    with torch.no_grad():
        for prompt, gold in samples:
            input_ids = text_to_token_ids(prompt, tokenizer).to(device)
            out = generate_text_simple(model, input_ids, max_new_tokens=max_new_tokens,
                                       context_size=model.pos_emb.weight.shape[0])
            gen_ids = out[0, input_ids.size(1):].tolist()
            gen_text = tokenizer.decode(gen_ids)
            pred = normalize_answer(gen_text)
            gold_n = normalize_answer(gold)

            if gold_n in {"YES", "NO"}:
                reach_total += 1
                if pred == gold_n:
                    reach_correct += 1
            else:
                sp_total += 1
                if pred == gold_n:
                    sp_correct += 1

    model.train()
    reach_acc = reach_correct / reach_total if reach_total else 0.0
    sp_acc = sp_correct / sp_total if sp_total else 0.0
    return reach_acc, sp_acc

def main():
    """Run end-to-end fine-tuning and save checkpoints/metrics/plots."""
    set_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # -------------------------
    # Load graph corpora
    # -------------------------
    train_path = "data_graph/train.txt"
    val_path   = "data_graph/val.txt"

    if not (os.path.exists(train_path) and os.path.exists(val_path)):
        raise FileNotFoundError(
            "Missing data_graph/train.txt or data_graph/val.txt.\n"
            "Run:\n"
            "  python graph_data_gen_balanced.py\n"
            "  python graph_build_corpus.py"
        )

    with open(train_path, "r", encoding="utf-8") as f:
        train_text = f.read()
    with open(val_path, "r", encoding="utf-8") as f:
        val_text = f.read()

    # -------------------------
    # IMPORTANT: model context_length must stay 1024 to load GPT-2 weights
    # You can still train with shorter sequences via max_length in the DataLoader.
    # -------------------------
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 1024,   # keep 1024 for pretrained weights compatibility
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": True
    }

    OTHER = {
        "learning_rate": 5e-5,   # finetuning lr (smaller than training from scratch)
        "num_epochs": 2,
        "batch_size": 4,
        "weight_decay": 0.1,
        "max_length": 256,       # speed: shorter windows
        "stride": 256,
        "eval_freq": 50
    }

    # -------------------------
    # Build model + load pretrained GPT-2 small (124M) weights
    # -------------------------
    model = GPTModel(GPT_CONFIG_124M).to(device)

    print("Downloading/loading GPT-2 (124M) pretrained weights...")
    settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)
    print("Loaded pretrained weights into local GPTModel.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=OTHER["learning_rate"],
        weight_decay=OTHER["weight_decay"]
    )

    # -------------------------
    # DataLoaders (your existing sliding-window LM setup)
    # -------------------------
    train_loader = create_dataloader_v1(
        train_text,
        batch_size=OTHER["batch_size"],
        max_length=OTHER["max_length"],
        stride=OTHER["stride"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        val_text,
        batch_size=OTHER["batch_size"],
        max_length=OTHER["max_length"],
        stride=OTHER["stride"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    tokenizer = tiktoken.get_encoding("gpt2")

    # Fixed small validation subset for fast frequent evaluation
    val_samples_all = parse_corpus_blocks(val_path)
    rng = random.Random(123)
    rng.shuffle(val_samples_all)
    fast_eval_samples = val_samples_all[:200]

    # -------------------------
    # Train (SFT via next-token on prompt+answer text)
    # -------------------------
    os.makedirs("graph_runs", exist_ok=True)
    best_combined = -1.0
    best_reach = -1.0
    best_sp = -1.0

    metrics_path = "graph_runs/metrics.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "reach_acc", "sp_acc", "combined"])

    def extra_eval_fn(model, device, global_step, train_loss, val_loss):
        nonlocal best_combined, best_reach, best_sp
        reach_acc, sp_acc = evaluate_graph_metrics(model, tokenizer, fast_eval_samples, device, max_new_tokens=8)
        combined = 0.5 * (reach_acc + sp_acc)
        print(f"Step {global_step:06d}: Reach acc {reach_acc:.3f} | SP acc {sp_acc:.3f} | Combined {combined:.3f}")

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([global_step, f"{train_loss:.6f}", f"{val_loss:.6f}",
                             f"{reach_acc:.6f}", f"{sp_acc:.6f}", f"{combined:.6f}"])

        if combined > best_combined:
            best_combined = combined
            torch.save(model.state_dict(), "graph_runs/gpt2_graph_sft_best.pth")
            print("Saved new best combined checkpoint: graph_runs/gpt2_graph_sft_best.pth")
        if reach_acc > best_reach:
            best_reach = reach_acc
            torch.save(model.state_dict(), "graph_runs/gpt2_graph_sft_best_reach.pth")
            print("Saved new best reach checkpoint: graph_runs/gpt2_graph_sft_best_reach.pth")
        if sp_acc > best_sp:
            best_sp = sp_acc
            torch.save(model.state_dict(), "graph_runs/gpt2_graph_sft_best_sp.pth")
            print("Saved new best SP checkpoint: graph_runs/gpt2_graph_sft_best_sp.pth")

    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=OTHER["num_epochs"],
        eval_freq=OTHER["eval_freq"],
        eval_iter=2,
        start_context="### Graph:\nN=4\n0: 1\n1: 0 2\n2: 1 3\n3: 2\n\n### Question:\nIs there a path from 0 to 3?\n\n### Answer:\n",
        tokenizer=tokenizer,
        extra_eval_fn=extra_eval_fn
    )

    # -------------------------
    # Save
    # -------------------------
    os.makedirs("graph_runs", exist_ok=True)
    ckpt_path = "graph_runs/gpt2_graph_sft.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("Saved finetuned model to:", ckpt_path)

    # loss plot
    epochs_tensor = torch.linspace(0, OTHER["num_epochs"], len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, out_path="graph_runs/loss.pdf")
    print("Saved loss plot to graph_runs/loss.pdf")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()

