from dataclasses import FrozenInstanceError
from unittest import TestCase

from metadata_fixtures import DENSE, LARGER, OLMOE, ORDER, QWEN3, TINY, Stub, inventory
from selfedit.inspection import describe, identify


class CatalogTests(TestCase):
    def test_four_synthetic_profiles(self):
        for cfg, width, dim, per_layer in ((DENSE, 4864, 64, 3), (LARGER, 8960, 128, 3),
                                           (OLMOE, 1024, 128, 193), (QWEN3, 768, 128, 385)):
            with self.subTest(family=cfg["model_type"]):
                cat = describe(cfg, inventory(cfg))
                a = cat.architecture
                self.assertEqual((a.intermediate, a.head_dim), (width, dim))
                self.assertEqual(len(cat.parameters), per_layer * a.layers)
                self.assertEqual(cat.layout, "separate" if a.experts else "dense")
                end = a.experts - 1 if a.experts else None
                last = cat.projection(a.layers - 1, "down", end)
                self.assertEqual(last.parameter.shape, (a.hidden, width))
                self.assertEqual(last.parameter.expert_id, end)
                self.assertEqual(last.parameter.dtype, "bfloat16")
                if a.experts:
                    packed = describe(cfg, inventory(cfg, True), fused_order=ORDER)
                    self.assertEqual(packed.layout, "fused")
                    self.assertEqual(packed.memory(batch=1, tokens=4), cat.memory(batch=1, tokens=4))
                    self.assertEqual(packed.projection(a.layers - 1, "gate", end).axis_ranges,
                                     ((end, end + 1), (0, width), (0, a.hidden)))

    def test_fused_ranges_and_router_boundary(self):
        cat = describe(TINY, inventory(TINY, True), fused_order=ORDER)
        self.assertEqual(cat.projection(1, "up", 3).axis_ranges, ((3, 4), (5, 10), (0, 6)))
        self.assertEqual(cat.projection(1, "gate", 3).axis_ranges, ((3, 4), (0, 5), (0, 6)))
        self.assertEqual(cat.projection(0, "down", 0).axis_ranges, ((0, 1), (0, 6), (0, 5)))
        routers = [p for p in cat.parameters if p.component == "router"]
        self.assertEqual([p.layer for p in routers], [0, 1])
        self.assertTrue(all(p.name.endswith("mlp.gate.weight") for p in routers))
        for address in ((1, "router", 0), (1, "gate.weight", 1), (1, "up", True),
                        (-1, "down", 0), (2, "up", 0), (True, "up", 0), (1, "up", 4),
                        (0, "up", None), (0, "down", -1), (0, "gate_up", 0)):
            with self.subTest(address=address), self.assertRaises(ValueError):
                cat.projection(*address)

    def test_dense_boundary_and_restricted_inventory(self):
        rows = list(inventory(DENSE))
        other = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                 "model.layers.0.input_layernorm.weight", "model.norm.weight", "lm_head.weight"]
        rows.extend((name, Stub((896,), "float32")) for name in other)
        cat = describe(DENSE, reversed(rows))
        self.assertEqual({p.name for p in cat.parameters if p.component == "restricted"}, set(other))
        self.assertEqual(cat.projection(0, "gate").parameter.name, "model.layers.0.mlp.gate_proj.weight")
        with self.assertRaises(ValueError):
            cat.projection(0, "down", 0)
        with self.assertRaises(ValueError):
            cat.projection(0, "lm_head")

    def test_no_tensor_references_or_mutable_output(self):
        rows = list(inventory(TINY))
        cfg = TINY.copy()
        cat = describe(cfg, rows)
        p = cat.projection(0, "gate", 0).parameter
        rows[1][1].shape = (1,)
        cfg["num_experts"] = 9
        self.assertEqual((p.shape, cat.architecture.experts), ((5, 6), 4))
        with self.assertRaises(FrozenInstanceError):
            p.shape = ()
        self.assertEqual(set(vars(p)), {"name", "shape", "dtype", "layer", "component", "expert_id"})

    def test_unsupported_configs(self):
        for cfg in (dict(TINY, model_type="unknown"), dict(TINY, architectures=["Other"]),
                    dict(TINY, num_experts_per_tok=5), dict(TINY, norm_topk_prob=1),
                    dict(TINY, num_hidden_layers=True), dict(TINY, num_key_value_heads=3),
                    dict(DENSE, num_experts=8), dict(DENSE, hidden_size=895),
                    dict(DENSE, head_dim=32), dict(QWEN3, decoder_sparse_step=2),
                    dict(QWEN3, mlp_only_layers=[0]), dict(QWEN3, moe_intermediate_size=0)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                identify(cfg)

    def test_partial_duplicate_mixed_and_malformed_layouts(self):
        rows = list(inventory(TINY))
        fused = list(inventory(TINY, True))
        key, obj = rows[1]
        bad = [rows[:-1], rows + [rows[0]], rows[:13] + fused[3:], rows + [("extra.mlp.x", obj)],
               [(rows[0][0], Stub((6, 4)))] + rows[1:],
               [(fused[0][0], fused[0][1]), (fused[1][0], Stub((4, 6, 10)))] + fused[2:]]
        for name in (key.replace(".0.mlp", ".2.mlp"), key.replace(".0.mlp", ".00.mlp"),
                     key.replace("experts.0", "experts.4"), key + ".extra",
                     key.replace("gate_proj", "gate"), "other.weight"):
            bad.append([rows[0], (name, obj), *rows[2:]])
        for stub in (Stub((6, 5)), Stub((0, 6)), Stub((True, 6)), Stub((5, 6), "int8")):
            bad.append([rows[0], (key, stub), *rows[2:]])
        for n, data in enumerate(bad):
            with self.subTest(case=n), self.assertRaises(ValueError):
                order = ORDER if any(k.endswith("gate_up_proj") for k, _ in data) else None
                describe(TINY, data, fused_order=order)

    def test_fusion_requires_declared_order(self):
        for order in (None, ("up", "gate")):
            with self.assertRaises(ValueError):
                describe(TINY, inventory(TINY, True), fused_order=order)
        with self.assertRaises(ValueError):
            describe(TINY, inventory(TINY), fused_order=ORDER)

    def test_memory_components_and_no_active_expert_discount(self):
        rows = list(inventory(TINY)) + [("model.norm.weight", Stub((6,), "float32"))]
        m = describe(TINY, rows).memory(batch=2, tokens=3)
        self.assertEqual(m.mlp_and_router_bytes, 2 * (4 * 6 + 4 * 3 * 5 * 6) * 2)
        self.assertEqual(m.listed_parameter_bytes, m.mlp_and_router_bytes + 24)
        self.assertEqual(m.kv_cache_bytes, 2 * 2 * 3 * 2 * 1 * 3 * 2)
        self.assertEqual(m.router_logits_bytes, 2 * 3 * 2 * 4 * 4)
        dense = describe(DENSE, inventory(DENSE))
        self.assertEqual(dense.memory(batch=1, tokens=2048).router_logits_bytes, 0)
        for invalid in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                dense.memory(batch=1, tokens=invalid)
