"""Build train/val text corpora from raw graph QA JSONL samples."""

"""
Build train/validation text corpora from raw graph QA JSONL data.

This script groups samples by graph_id to avoid leakage, formats each sample
into the project prompt template, and writes data_graph/train.txt + val.txt.
"""

import json
import random
from pathlib import Path


RULES = (
    "Rules:\n"
    "- For reachability answer exactly YES or NO.\n"
    "- For shortest path length answer an integer or NO_PATH.\n"
    "- Answer with a single token only (no extra words or punctuation).\n"
)


def normalize_answer(answer: str) -> str:
    """Trim answer text to a canonical token string."""
    return answer.strip()


def validate_answer(answer: str) -> None:
    """Validate that an answer token follows project label rules."""
    if answer in {"YES", "NO", "NO_PATH"}:
        return
    if answer.isdigit():
        return
    raise ValueError(f"Invalid answer token: {answer!r}")

def format_sample(graph_text: str, question: str, answer: str, include_rules=True) -> str:
    """Render one sample in the exact training prompt format."""
    rules_block = ("### " + RULES + "\n") if include_rules else ""
    return (
        "### Task:\n"
        "Answer the question about the given undirected graph.\n\n"
        "### Graph:\n"
        f"{graph_text}\n\n"
        "### Question:\n"
        f"{question}\n\n"
        f"{rules_block}"
        "### Answer:\n"
        f"{answer}\n\n"
        "-----\n\n"
    )

def main(
    raw_path="data_graph/raw.jsonl",
    out_train="data_graph/train.txt",
    out_val="data_graph/val.txt",
    seed=0,
    val_ratio=0.05,
    include_rules=True
):
    """Create train/val corpus files from data_graph/raw.jsonl."""
    Path("data_graph").mkdir(exist_ok=True)
    rng = random.Random(seed)

    # group rows by graph_id
    by_gid = {}
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = r.get("graph_id")
            if gid is None:
                raise ValueError("raw.jsonl must include graph_id. Re-generate raw.jsonl with graph_id.")
            by_gid.setdefault(gid, []).append(r)

    gids = list(by_gid.keys())
    rng.shuffle(gids)

    n_val_graphs = max(1, int(len(gids) * val_ratio))
    val_gids = set(gids[:n_val_graphs])
    train_gids = gids[n_val_graphs:]

    if val_gids.intersection(train_gids):
        raise RuntimeError("Train/val leakage detected: overlapping graph_id values.")

    def write_split(gids_list, out_path):
        text = []
        for gid in gids_list:
            for r in by_gid[gid]:
                ans = normalize_answer(r["answer"])
                validate_answer(ans)
                text.append(format_sample(r["graph_text"], r["question"], ans, include_rules=include_rules))
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("".join(text))
        return len(text)

    n_train = write_split(train_gids, out_train)
    n_val = write_split(list(val_gids), out_val)

    print(f"Train graphs: {len(train_gids)} | samples: {n_train} -> {out_train}")
    print(f"Val graphs:   {len(val_gids)} | samples: {n_val} -> {out_val}")

if __name__ == "__main__":
    main()

