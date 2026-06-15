#!/usr/bin/env python3
"""CPU smoke test for TTT memory state updates (no GPU / DreamZero weights needed)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from groot.vla.model.dreamzero.modules.ttt_memory import (
    TTTMemoryConfig,
    build_ttt_attention_context,
    create_ttt_memory_state,
    update_ttt_memory_state,
)


def main() -> None:
    batch_size = 2
    num_heads = 4
    head_dim = 8
    max_local = 10
    config = TTTMemoryConfig(num_memory_tokens=4, learning_rate=0.1)

    state = create_ttt_memory_state(
        batch_size=batch_size,
        num_heads=num_heads,
        head_dim=head_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
        config=config,
    )

    new_k = torch.randn(batch_size, 6, num_heads, head_dim)
    new_v = torch.randn(batch_size, 6, num_heads, head_dim)
    state = update_ttt_memory_state(state, new_k, new_v, max_local, config.learning_rate)

    assert state.local_k.shape[1] <= max_local
    assert state.mem_k.shape == (batch_size, config.num_memory_tokens, num_heads, head_dim)
    assert state.fast_w_k.shape == (head_dim, head_dim)

    attn_k, attn_v = build_ttt_attention_context(state, new_k[:, :2], new_v[:, :2])
    assert attn_k.shape[1] == config.num_memory_tokens + state.local_k.shape[1] + 2

    # Eviction should trigger fast-weight change.
    w_before = state.fast_w_k.clone()
    overflow_k = torch.randn(batch_size, max_local + 5, num_heads, head_dim)
    overflow_v = torch.randn(batch_size, max_local + 5, num_heads, head_dim)
    state2 = update_ttt_memory_state(state, overflow_k, overflow_v, max_local, config.learning_rate)
    assert not torch.allclose(w_before, state2.fast_w_k)

    print("TTT memory smoke test passed.")


if __name__ == "__main__":
    main()
