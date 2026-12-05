"""Shape-only synthetic objects. The four profiles are structural subsets of config fields."""
from dataclasses import dataclass

DENSE = dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_size=896,
             intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
             num_key_value_heads=2)
LARGER = dict(DENSE, hidden_size=1536, intermediate_size=8960, num_hidden_layers=28,
              num_attention_heads=12)
OLMOE = dict(model_type="olmoe", architectures=["OlmoeForCausalLM"], hidden_size=2048,
             intermediate_size=1024, num_hidden_layers=16, num_attention_heads=16,
             num_key_value_heads=16, num_experts=64, num_experts_per_tok=8,
             norm_topk_prob=False)
QWEN3 = dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"],
             hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768,
             num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4,
             head_dim=128, num_experts=128, num_experts_per_tok=8,
             norm_topk_prob=True, mlp_only_layers=[], decoder_sparse_step=1)
TINY = dict(OLMOE, hidden_size=6, intermediate_size=5, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, num_experts=4,
            num_experts_per_tok=2)
ORDER = ("gate", "up")


@dataclass
class Stub:
    shape: tuple[int, ...]
    dtype: str = "torch.bfloat16"

    def __getattr__(self, name):
        raise AssertionError(f"unexpected tensor access {name}")

    def __getitem__(self, key):
        raise AssertionError("tensor indexing forbidden")

    def __setitem__(self, key, value):
        raise AssertionError("writes forbidden")


def inventory(config, fused=False):
    h = config["hidden_size"]
    width = config.get("moe_intermediate_size", config["intermediate_size"])
    count = config.get("num_experts", 0)
    for layer in range(config["num_hidden_layers"]):
        base = f"model.layers.{layer}.mlp."
        if count:
            yield base + "gate.weight", Stub((count, h))
        if fused:
            yield base + "experts.gate_up_proj", Stub((count, 2 * width, h))
            yield base + "experts.down_proj", Stub((count, h, width))
        else:
            for index in range(max(1, count)):
                path = base + (f"experts.{index}." if count else "")
                yield path + "gate_proj.weight", Stub((width, h))
                yield path + "up_proj.weight", Stub((width, h))
                yield path + "down_proj.weight", Stub((h, width))
