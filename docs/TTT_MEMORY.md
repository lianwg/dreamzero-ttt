# TTT Memory on DreamZero

Replace the growing KV cache during **closed-loop inference** with **TTT (Test-Time Training) memory**:

- **Fixed memory tokens** (`mem_k`, `mem_v`) generated from fast weights → O(1) long-range footprint
- **Bounded local window** (same `max_attention_size` as before) for recent tokens
- When the local window overflows, evicted keys/values update fast weights via one gradient step (TTT-Linear)

Training (teacher forcing) is unchanged. TTT only applies when `kv_cache` is active at inference.

## Enable

**Option A — environment variable (quick toggle):**

```bash
export USE_TTT_MEMORY=1
# optional tuning
export TTT_LEARNING_RATE=0.05   # not wired yet; use config below
```

**Option B — config (Hydra / YAML):**

```yaml
use_ttt_memory: true
ttt_learning_rate: 0.05
ttt_num_memory_tokens: 16
```

## Compare baseline vs TTT

| Setting | Memory |
|---------|--------|
| Default | Growing KV cache, truncated to `max_attention_size` |
| `USE_TTT_MEMORY=1` | TTT fast weights + fixed memory tokens + local window |

Run the same eval twice and compare success rate / long-horizon retention.

## Files touched

| File | Role |
|------|------|
| `groot/vla/model/dreamzero/modules/ttt_memory.py` | TTT state + update rules |
| `groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py` | Self-attn branch for TTT |
| `groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py` | Create TTT caches, config |

## Smoke test (CPU, no weights)

```bash
cd dreamzero
python scripts/test_ttt_memory.py
```

## Notes

- **TensorRT** (`ENABLE_TENSORRT=1`) expects tensor KV caches; disable TRT when using TTT.
- This is a **first baseline** (TTT-Linear + hybrid local window), not a full DexWorld Dual-State reimplementation.
- Hyperparams (`ttt_learning_rate`, `ttt_num_memory_tokens`) should be tuned on short LIBERO rollouts.
