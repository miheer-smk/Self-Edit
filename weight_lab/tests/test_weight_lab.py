"""Unit tests for weight_lab reversible transactions, LASER SVD, and AlphaEdit null-space projection."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from weight_lab.edits import (
    apply_alphaedit_nullspace_steering,
    apply_column_scale,
    apply_laser_svd,
    apply_random_norm_matched_control,
)
from weight_lab.transactions import (
    WeightTransaction,
    find_mlp_down_proj_names,
    inspect_layer_weight_stats,
    model_subset_sha256,
)


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(d_model, d_inter, bias=False)
        self.mlp.down_proj = nn.Linear(d_inter, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, d_inter: int = 24, n_layers: int = 3) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(d_model, d_inter) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return x


class _DummyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 32):
        ids = [(ord(ch) % 30) + 1 for ch in text[:max_length]] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class WeightLabTests(unittest.TestCase):
    def test_reversible_transaction_exact_rollback(self) -> None:
        model = _TinyLM()
        names = [n for _, n in find_mlp_down_proj_names(model)]
        self.assertEqual(len(names), 3)
        orig_sha = model_subset_sha256(model, names)

        with WeightTransaction(model, [names[1]], auto_rollback=True) as tx:
            apply_column_scale(model, layer=1, scale=3.0)
            edited_sha = tx.record_edited_hash()
            self.assertNotEqual(edited_sha, tx.pre_sha256)

        self.assertTrue(tx.restored_exact)
        self.assertEqual(model_subset_sha256(model, names), orig_sha)

    def test_laser_svd_reduces_rank_and_rolls_back(self) -> None:
        model = _TinyLM()
        names = [n for _, n in find_mlp_down_proj_names(model)]
        with WeightTransaction(model, [names[2]], auto_rollback=True) as tx:
            info = apply_laser_svd(model, layers=[2], rank_fraction=0.5)
            self.assertEqual(info["layers"][0]["keep_rank"], 8)
            self.assertGreater(info["layers"][0]["relative_l2_delta"], 0.0)
            w = dict(model.named_parameters())[names[2]]
            s = torch.linalg.svdvals(w.float())
            self.assertLess(float(s[8].item()), 1e-4)
        self.assertTrue(tx.restored_exact)

    def test_alphaedit_nullspace_suppresses_preservation_leakage(self) -> None:
        model = _TinyLM(vocab=32, d_model=16, d_inter=48, n_layers=3)
        tok = _DummyTokenizer()
        names = [n for _, n in find_mlp_down_proj_names(model)]
        with WeightTransaction(model, [names[1]], auto_rollback=True) as tx:
            info = apply_alphaedit_nullspace_steering(
                model,
                tok,
                layer=1,
                pos_prompts=["good answer 1234", "correct solution 5678"],
                neg_prompts=["wrong error zzzz", "bad failure yyyy"],
                preserve_prompts=["keep stable alpha", "preserve beta gamma", "anchor delta"],
                alpha=0.5,
                preserve_energy_cutoff=0.999,
            )
            self.assertLess(info["preservation_output_leakage_rel"], 1e-3)
            self.assertGreater(info["target_output_shift_rel"], 1e-4)
        self.assertTrue(tx.restored_exact)

    def test_random_control_and_layer_stats(self) -> None:
        model = _TinyLM()
        names = [n for _, n in find_mlp_down_proj_names(model)]
        stats = inspect_layer_weight_stats(model)
        self.assertEqual(len(stats), 3)
        with WeightTransaction(model, [names[0]], auto_rollback=True) as tx:
            info = apply_random_norm_matched_control(model, layer=0, target_relative_l2=0.02, seed=7)
            self.assertEqual(info["seed"], 7)
        self.assertTrue(tx.restored_exact)


if __name__ == "__main__":
    unittest.main()
