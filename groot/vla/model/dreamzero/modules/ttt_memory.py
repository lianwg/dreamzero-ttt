"""Test-Time Training (TTT) memory for DreamZero closed-loop inference.

Replaces the growing KV cache with:
  - fixed-size memory tokens derived from fast weights (O(1) long-range), and
  - a bounded local sliding window (recent tokens, same role as max_attention_size).

Reference: Sun et al., "Learning to (Learn at Test Time)" (TTT-Linear).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TTTMemoryConfig:
    num_memory_tokens: int = 16
    learning_rate: float = 0.05


@dataclass
class TTTMemoryState:
    """Per-DiT-layer TTT state (replaces ``[2, B, L, H, D]`` KV tensor)."""

    local_k: torch.Tensor
    local_v: torch.Tensor
    fast_w_k: torch.Tensor
    fast_w_v: torch.Tensor
    mem_k: torch.Tensor
    mem_v: torch.Tensor
    prototypes: torch.Tensor

    def clone(self) -> "TTTMemoryState":
        return TTTMemoryState(
            local_k=self.local_k.clone(),
            local_v=self.local_v.clone(),
            fast_w_k=self.fast_w_k.clone(),
            fast_w_v=self.fast_w_v.clone(),
            mem_k=self.mem_k.clone(),
            mem_v=self.mem_v.clone(),
            prototypes=self.prototypes.clone(),
        )


def is_ttt_memory_state(cache: object) -> bool:
    return isinstance(cache, TTTMemoryState)


def create_ttt_memory_state(
    batch_size: int,
    num_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    config: TTTMemoryConfig | None = None,
) -> TTTMemoryState:
    config = config or TTTMemoryConfig()
    num_memory_tokens = config.num_memory_tokens

    prototypes = torch.randn(num_memory_tokens, head_dim, device=device, dtype=dtype)
    prototypes = F.normalize(prototypes, dim=-1)

    # Start slightly off identity so TTT inner-loop gradients are non-trivial.
    fast_w_k = torch.eye(head_dim, device=device, dtype=dtype) + 0.01 * torch.randn(
        head_dim, head_dim, device=device, dtype=dtype
    )
    fast_w_v = torch.eye(head_dim, device=device, dtype=dtype) + 0.01 * torch.randn(
        head_dim, head_dim, device=device, dtype=dtype
    )
    mem_k, mem_v = _generate_memory_tokens(
        fast_w_k,
        fast_w_v,
        prototypes,
        batch_size,
        num_heads,
    )

    return TTTMemoryState(
        local_k=torch.zeros(batch_size, 0, num_heads, head_dim, device=device, dtype=dtype),
        local_v=torch.zeros(batch_size, 0, num_heads, head_dim, device=device, dtype=dtype),
        fast_w_k=fast_w_k,
        fast_w_v=fast_w_v,
        mem_k=mem_k,
        mem_v=mem_v,
        prototypes=prototypes,
    )


def _generate_memory_tokens(
    fast_w_k: torch.Tensor,
    fast_w_v: torch.Tensor,
    prototypes: torch.Tensor,
    batch_size: int,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map prototype vectors through fast weights -> fixed memory token bank."""
    mem_k_1d = prototypes @ fast_w_k
    mem_v_1d = prototypes @ fast_w_v
    mem_k = mem_k_1d.unsqueeze(0).unsqueeze(2).expand(batch_size, -1, num_heads, -1)
    mem_v = mem_v_1d.unsqueeze(0).unsqueeze(2).expand(batch_size, -1, num_heads, -1)
    return mem_k, mem_v


def _ttt_linear_step(
    weight: torch.Tensor,
    tokens: torch.Tensor,
    learning_rate: float,
) -> torch.Tensor:
    """One TTT inner-loop step: W <- W - lr * grad_W ||tokens @ W - tokens||^2."""
    if tokens.numel() == 0:
        return weight

    with torch.enable_grad():
        w = weight.detach().clone().requires_grad_(True)
        pred = tokens @ w
        loss = F.mse_loss(pred, tokens)
        grad_w = torch.autograd.grad(loss, w)[0]

    return (w - learning_rate * grad_w).detach()


def update_ttt_memory_state(
    state: TTTMemoryState,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    max_local_tokens: int,
    learning_rate: float,
) -> TTTMemoryState:
    """Append new keys/values, evict overflow into fast weights, refresh memory tokens."""
    batch_size, _, num_heads, head_dim = new_k.shape

    local_k = torch.cat([state.local_k, new_k], dim=1)
    local_v = torch.cat([state.local_v, new_v], dim=1)

    fast_w_k = state.fast_w_k
    fast_w_v = state.fast_w_v

    if local_k.shape[1] > max_local_tokens:
        evict_len = local_k.shape[1] - max_local_tokens
        evict_k = local_k[:, :evict_len]
        evict_v = local_v[:, :evict_len]
        local_k = local_k[:, -max_local_tokens:]
        local_v = local_v[:, -max_local_tokens:]

        k_flat = evict_k.reshape(-1, head_dim)
        v_flat = evict_v.reshape(-1, head_dim)

        fast_w_k = _ttt_linear_step(fast_w_k, k_flat, learning_rate)
        fast_w_v = _ttt_linear_step(fast_w_v, v_flat, learning_rate)

    mem_k, mem_v = _generate_memory_tokens(
        fast_w_k,
        fast_w_v,
        state.prototypes,
        batch_size,
        num_heads,
    )

    return TTTMemoryState(
        local_k=local_k,
        local_v=local_v,
        fast_w_k=fast_w_k,
        fast_w_v=fast_w_v,
        mem_k=mem_k,
        mem_v=mem_v,
        prototypes=state.prototypes,
    )


def build_ttt_attention_context(
    state: TTTMemoryState,
    query_k: torch.Tensor,
    query_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concat [memory tokens | local window | current tokens] for attention."""
    attn_k = torch.cat([state.mem_k, state.local_k, query_k], dim=1)
    attn_v = torch.cat([state.mem_v, state.local_v, query_v], dim=1)
    return attn_k, attn_v
