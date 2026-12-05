"""Synthetic structural byte estimates. No model or weight tensors are constructed."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests/inspection")]
from metadata_fixtures import DENSE, LARGER, OLMOE, QWEN3, inventory
from selfedit.inspection import describe

print("Batch 1, 2048 positions, BF16 projections/KV, FP32 retained routing logits")
print("profile | MLP+router GiB | KV MiB | router MiB")
for name, cfg in zip(("Qwen2.5-0.5B", "Qwen2.5-1.5B", "OLMoE", "Qwen3-MoE"),
                     (DENSE, LARGER, OLMOE, QWEN3), strict=True):
    cat = describe(cfg, inventory(cfg))
    m = cat.memory(batch=1, tokens=2048)
    print(f"{name} | {m.mlp_and_router_bytes / 2**30:.4f} | "
          f"{m.kv_cache_bytes / 2**20:.0f} | {m.router_logits_bytes / 2**20:.0f}")
