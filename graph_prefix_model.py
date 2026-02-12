"""Graph Encoder -> Prefix -> GPT-2 wrapper.

Goal:
- Keep the original GPT pipeline unchanged.
- Add graph information as a learned prefix (instead of changing GPT internals).

Why:
- This enables a fair comparison between:
  1) baseline GPT (text-only input)
  2) GPT + graph encoder prefix (same GPT, extra graph signal)

Flow:
Graph -> GraphEncoder -> PrefixAdapter -> prefix embeddings -> GPT blocks -> logits.
"""

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


Adjacency = Dict[int, List[int]]


def build_a_hat(adj: Adjacency, n_nodes: int, device: torch.device) -> torch.Tensor:
    """Build D^{-1/2}(A+I)D^{-1/2} from adjacency list."""
    a = torch.zeros((n_nodes, n_nodes), dtype=torch.float32, device=device)
    for u in range(n_nodes):
        for v in adj.get(u, []):
            if 0 <= v < n_nodes:
                a[u, v] = 1.0

    a_tilde = a + torch.eye(n_nodes, dtype=torch.float32, device=device)
    deg = a_tilde.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return deg_inv_sqrt.unsqueeze(1) * a_tilde * deg_inv_sqrt.unsqueeze(0)


class GraphEncoder(nn.Module):
    """Two-step message passing encoder without external graph libs."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(3, hidden_dim, bias=False)
        self.w1 = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.w2 = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)

    def _build_node_features(
        self,
        adj: Adjacency,
        n_nodes: int,
        start: int,
        goal: int,
        device: torch.device,
    ) -> torch.Tensor:
        x = torch.zeros((n_nodes, 3), dtype=torch.float32, device=device)
        x[start, 0] = 1.0  # is_start
        x[goal, 1] = 1.0   # is_goal

        denom = float(max(1, n_nodes - 1))
        for i in range(n_nodes):
            x[i, 2] = len(adj.get(i, [])) / denom  # normalized degree
        return x

    def encode_one(
        self,
        adj: Adjacency,
        n_nodes: int,
        start: int,
        goal: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_hat = build_a_hat(adj, n_nodes, device)
        x = self._build_node_features(adj, n_nodes, start, goal, device)

        h = torch.relu(self.in_proj(x))
        h = torch.relu((a_hat @ h) @ self.w1)
        h = torch.relu((a_hat @ h) @ self.w2)

        g = h.mean(dim=0)
        h_start = h[start]
        h_goal = h[goal]
        return g, h_start, h_goal

    def forward(
        self,
        adjs: Sequence[Adjacency],
        n_nodes_list: Sequence[int],
        starts: Sequence[int],
        goals: Sequence[int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gs = []
        hs = []
        hg = []
        for adj, n_nodes, s, t in zip(adjs, n_nodes_list, starts, goals):
            g, h_s, h_g = self.encode_one(adj, n_nodes, s, t, device)
            gs.append(g)
            hs.append(h_s)
            hg.append(h_g)
        return torch.stack(gs, dim=0), torch.stack(hs, dim=0), torch.stack(hg, dim=0)


class PrefixAdapter(nn.Module):
    """Project graph summary into learnable prefix embeddings."""

    def __init__(self, graph_dim: int, d_model: int, prefix_tokens: int):
        super().__init__()
        self.prefix_tokens = prefix_tokens
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(graph_dim * 3, graph_dim * 3),
            nn.ReLU(),
            nn.Linear(graph_dim * 3, prefix_tokens * d_model),
        )

    def forward(self, g: torch.Tensor, h_start: torch.Tensor, h_goal: torch.Tensor) -> torch.Tensor:
        z = torch.cat([g, h_start, h_goal], dim=-1)
        out = self.mlp(z)
        bsz = out.size(0)
        return out.view(bsz, self.prefix_tokens, self.d_model)


class GraphPrefixGPT(nn.Module):
    """Wrap existing GPTModel and prepend graph-conditioned prefix."""

    def __init__(self, gpt_model: nn.Module, graph_encoder: GraphEncoder, prefix_adapter: PrefixAdapter):
        super().__init__()
        self.gpt = gpt_model
        self.graph_encoder = graph_encoder
        self.prefix_adapter = prefix_adapter
        self.prefix_tokens = prefix_adapter.prefix_tokens

    def forward(
        self,
        idx: torch.Tensor,
        adjs: Sequence[Adjacency],
        n_nodes_list: Sequence[int],
        starts: Sequence[int],
        goals: Sequence[int],
    ) -> torch.Tensor:
        bsz, t = idx.shape
        device = idx.device

        g, h_start, h_goal = self.graph_encoder(adjs, n_nodes_list, starts, goals, device)
        prefix = self.prefix_adapter(g, h_start, h_goal)  # (B, P, d_model)
        p = prefix.size(1)

        total = p + t
        if total > self.gpt.cfg["context_length"]:
            raise ValueError(
                f"Sequence length with prefix ({total}) exceeds context_length "
                f"{self.gpt.cfg['context_length']}"
            )

        tok = self.gpt.tok_emb(idx)  # (B,T,d_model)
        pos = torch.arange(total, device=device).unsqueeze(0).expand(bsz, -1)
        prefix = prefix + self.gpt.pos_emb(pos[:, :p])
        tok = tok + self.gpt.pos_emb(pos[:, p:])

        x = torch.cat([prefix, tok], dim=1)  # (B,P+T,d_model)
        x = self.gpt.drop_emb(x)
        for block in self.gpt.trf_blocks:
            x = block(x)
        x = self.gpt.final_norm(x)
        logits = self.gpt.out_head(x)  # (B,P+T,V)
        return logits[:, p:, :]  # token logits only
