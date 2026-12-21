"""Fast in-memory GPU ablation & coordinate-ascent hillclimber for Qwen3.5-0.8B circuits.

Optimizations for rapid dev-split iteration (bit-for-bit verified against the
unmodified 24-layer forward pass):
1. Updates ONLY active layer tensors in-place on GPU (~0.15s vs ~5s full alloc).
2. Only recompiles embed_tokens when a prior_* hyperparameter changes.
3. Skips exact-zero decoder layers during dev scoring (verified max_diff == 0.0).

Final evaluation ALWAYS uses the untouched evaluate.py on a frozen safetensors file.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from evaluate import QWEN, REFERENCE_REVISION
from fast_eval import (
    build_shell_model,
    composite_index,
    fast_predictions,
    get_cached_dev_samples,
    load_weights_into_model,
    score_detailed,
)
from weight_compiler import (
    ACTIVE_LAYERS,
    CircuitConfig,
    TokenizerAnalyzer,
    compile_active_weights,
    compile_weights,
    save_safetensors,
)


class _ZeroLayerProxy(nn.Module):
    """Exact no-op proxy for all-zero decoder layers (residual + 0 == residual)."""

    def forward(self, hidden_states, **kwargs):
        return hidden_states


class _ZeroLinearAttnProxy(nn.Module):
    """Exact no-op proxy for all-zero linear_attn submodules."""

    def forward(self, hidden_states, **kwargs):
        return torch.zeros_like(hidden_states)


class FastRunner:
    """Keeps a single Qwen3.5-0.8B model on GPU and evaluates compiled configs in ~1.5-2.5s."""

    def __init__(
        self,
        inputs_dir: Path,
        dev_cache: Path,
        controls_cache: Path,
        device: str = "cuda",
        batch_size: int = 8,
    ):
        self.inputs_dir = inputs_dir
        self.architecture = json.loads((inputs_dir / "architecture.json").read_text())
        self.eos = self.architecture["config"]["eos_token_id"]
        self.vocab_size = self.architecture["config"]["vocab_size"]
        self.device = device
        self.batch_size = batch_size

        self.analyzer = TokenizerAnalyzer(inputs_dir, self.architecture)
        tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=REFERENCE_REVISION)
        self.samples = get_cached_dev_samples(dev_cache, tokenizer)
        self.controls = json.loads(controls_cache.read_text())

        # Initial full load once on GPU
        self.shell = build_shell_model(self.architecture, device)
        init_cfg = CircuitConfig()
        full_tensors = compile_weights(self.analyzer, init_cfg)
        self.model = load_weights_into_model(self.shell, full_tensors, self.architecture, device)
        self.named_params = dict(self.model.named_parameters())
        self._last_prior_sig = self._prior_signature(init_cfg)

        # Verify zero-layer proxy is bit-for-bit identical before enabling speedup!
        self._install_verified_zero_proxies()

    def _prior_signature(self, cfg: CircuitConfig) -> tuple:
        d = asdict(cfg)
        return tuple((k, d[k]) for k in sorted(d) if k.startswith("prior_"))

    def _install_verified_zero_proxies(self):
        test_ids = torch.tensor([[self.eos, 279, 557, 264, 2545, 3745, 13]], device=self.device)
        test_mask = torch.ones_like(test_ids)
        with torch.inference_mode():
            ref_h = self.model.model(input_ids=test_ids, attention_mask=test_mask, use_cache=False).last_hidden_state.clone()

        # Replace inactive layers (not in ACTIVE_LAYERS) and inactive linear_attn (0, 4, 8, 12)
        for i in range(len(self.model.model.layers)):
            if i not in ACTIVE_LAYERS:
                self.model.model.layers[i] = _ZeroLayerProxy()
            elif i in (0, 4, 8, 12):
                self.model.model.layers[i].linear_attn = _ZeroLinearAttnProxy()

        with torch.inference_mode():
            fast_h = self.model.model(input_ids=test_ids, attention_mask=test_mask, use_cache=False).last_hidden_state
        max_diff = (ref_h - fast_h).abs().max().item()
        if max_diff > 0.0:
            raise RuntimeError(f"Zero-layer proxy mismatch: max_diff={max_diff}")
        print(f"Verified exact zero-layer proxy (max_diff={max_diff:.1e})", flush=True)

    def _apply_cfg_in_place(self, cfg: CircuitConfig):
        prior_sig = self._prior_signature(cfg)
        need_embed = prior_sig != self._last_prior_sig
        active = compile_active_weights(self.analyzer, cfg, include_embedding=need_embed)
        with torch.no_grad():
            for k, v in active.items():
                if k in self.named_params:
                    self.named_params[k].copy_(v, non_blocking=True)
        self._last_prior_sig = prior_sig

    def evaluate_cfg(self, cfg: CircuitConfig, label: str = "") -> dict:
        t0 = time.time()
        self._apply_cfg_in_place(cfg)
        torch.cuda.synchronize()
        t_compile = time.time() - t0
        t1 = time.time()
        res = score_detailed(
            self.samples,
            partial(
                fast_predictions,
                model=self.model,
                eos=self.eos,
                vocab_size=self.vocab_size,
                device=self.device,
                batch_size=self.batch_size,
            ),
        )
        t_eval = time.time() - t1
        idx = composite_index(res, self.controls["zero"], self.controls["reference"])
        record = {
            "label": label,
            "compile_sec": round(t_compile, 2),
            "eval_sec": round(t_eval, 2),
            "wikitext_bpb": round(res["wikitext"]["bits_per_byte"], 4),
            "wikitext_acc": round(res["wikitext"]["next_token_acc"] * 100, 2),
            "tinystories_bpb": round(res["tinystories"]["bits_per_byte"], 4),
            "tinystories_acc": round(res["tinystories"]["next_token_acc"] * 100, 2),
            "blimp_acc": round(res["blimp"]["accuracy"] * 100, 2),
            "blimp_correct": res["blimp"]["correct"],
            "blimp_categories": res["blimp"]["categories"],
            "lambada_acc": round(res["lambada"]["accuracy"] * 100, 2),
            "lambada_correct": res["lambada"]["correct"],
            "index": idx,
        }
        print(
            f"[{label:26s}] comp={idx['composite_0_100']:5.2f} | "
            f"WT={record['wikitext_bpb']:.3f} ({record['wikitext_acc']:4.1f}%) | "
            f"TS={record['tinystories_bpb']:.3f} ({record['tinystories_acc']:4.1f}%) | "
            f"BLiMP={record['blimp_correct']:3d}/268 ({record['blimp_acc']:5.1f}%) | "
            f"LAMBADA={record['lambada_correct']:2d}/96 ({record['lambada_acc']:4.1f}%) "
            f"({t_compile:.2f}s+{t_eval:.2f}s)",
            flush=True,
        )
        return record


def run_ablations(runner: FastRunner) -> list[dict]:
    """Progressive build-up ablation showing exact marginal contribution of each circuit."""
    stages = [
        (
            "01_unigram_bpe_inv",
            CircuitConfig(
                self_repeat_penalty=0.0,
                enable_syntax=False,
                enable_token_bigrams=False,
                enable_deltanet_ctx=False,
                enable_induction=False,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "02_+norep",
            CircuitConfig(
                enable_syntax=False,
                enable_token_bigrams=False,
                enable_deltanet_ctx=False,
                enable_induction=False,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "03_+syntax_L4",
            CircuitConfig(
                enable_syntax=True,
                enable_token_bigrams=False,
                enable_deltanet_ctx=False,
                enable_induction=False,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "04_+deltanet_L1",
            CircuitConfig(
                enable_syntax=True,
                enable_deltanet_ctx=True,
                enable_token_bigrams=False,
                enable_induction=False,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "05_+kv_bigrams_L8_12",
            CircuitConfig(
                enable_syntax=True,
                enable_deltanet_ctx=True,
                enable_token_bigrams=True,
                enable_induction=False,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "06_+induction_L7",
            CircuitConfig(
                enable_syntax=True,
                enable_deltanet_ctx=True,
                enable_token_bigrams=True,
                enable_induction=True,
                enable_cache=False,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "07_+cache_entity_L11",
            CircuitConfig(
                enable_syntax=True,
                enable_deltanet_ctx=True,
                enable_token_bigrams=True,
                enable_induction=True,
                enable_cache=True,
                enable_skip_ind=False,
                enable_rare_cache=False,
            ),
        ),
        (
            "08_+skip_class_L15",
            CircuitConfig(
                enable_syntax=True,
                enable_deltanet_ctx=True,
                enable_token_bigrams=True,
                enable_induction=True,
                enable_cache=True,
                enable_skip_ind=True,
                enable_rare_cache=False,
            ),
        ),
        (
            "09_+rare_cache_L19_all",
            CircuitConfig(),
        ),
    ]
    return [runner.evaluate_cfg(cfg, name) for name, cfg in stages]


def hillclimb(
    runner: FastRunner,
    start_cfg: CircuitConfig,
    rounds: int = 2,
) -> tuple[CircuitConfig, list[dict]]:
    """Coordinate-ascent search over circuit hyperparameters on the disjoint dev split."""
    # Fast non-embedding params first, then prior params!
    search_space = [
        ("ind1_gain", [4.5, 6.5, 8.5, 10.5]),
        ("ind1_stop_damp", [0.0, 1.5, 2.5, 3.8]),
        ("ind1_sink", [0.36, 0.44, 0.52]),
        ("ind2_gain", [4.5, 6.5, 8.5, 11.0]),
        ("ind2_sink", [0.54, 0.62, 0.70]),
        ("cache_gain", [2.5, 4.5, 6.5, 9.0]),
        ("cache_recent_gain", [0.0, 2.0, 4.0, 6.5]),
        ("cache_gate_bias", [-3.0, -2.0, -1.0, 0.0]),
        ("entity_gain", [8.0, 12.0, 16.0, 20.0]),
        ("entity_recent_gain", [3.0, 6.5, 10.0]),
        ("entity_gate_bias", [-3.6, -2.6, -1.8, -1.0]),
        ("rare_cache_gain", [0.0, 4.0, 7.0, 11.0]),
        ("rare_cache_gate_bias", [-3.8, -2.8, -1.8]),
        ("skip_ind_gain", [0.0, 2.5, 4.5, 6.5]),
        ("class_ind_gain", [0.0, 2.5, 4.5, 7.0]),
        ("class_ind_gate_bias", [-3.2, -2.2, -1.2]),
        ("bigram_gain", [1.8, 2.4, 3.2]),
        ("trigram_gain", [3.0, 4.4, 5.8]),
        ("self_repeat_penalty", [1.6, 2.4, 3.4]),
        ("syntax_det_stop_suppress", [1.0, 1.6, 2.4, 3.2]),
        ("syntax_det_noun_strength", [2.6, 3.6, 4.6]),
        ("syntax_subj_verb_strength", [1.4, 2.0, 2.8]),
        ("ctx_anaphor_strength", [2.2, 3.4, 4.8]),
        ("ctx_subj_verb_strength", [1.0, 1.8, 2.6]),
        # Prior parameters
        ("prior_bpe_survival_weight", [0.0, 0.25, 0.55, 0.85]),
        ("prior_stopword_boost", [0.5, 0.85, 1.25]),
        ("prior_comma_period_boost", [3.8, 4.4, 5.0]),
    ]

    best_cfg = copy.deepcopy(start_cfg)
    best_rec = runner.evaluate_cfg(best_cfg, "hc_start")
    best_score = best_rec["index"]["composite_0_100"]
    history = [best_rec]

    for rnd in range(1, rounds + 1):
        improved_in_round = False
        for param, values in search_space:
            cur_val = getattr(best_cfg, param)
            for val in values:
                if abs(val - cur_val) < 1e-6:
                    continue
                trial = copy.deepcopy(best_cfg)
                setattr(trial, param, val)
                rec = runner.evaluate_cfg(trial, f"r{rnd}_{param}={val}")
                score = rec["index"]["composite_0_100"]
                if score > best_score + 0.05:
                    best_score = score
                    best_cfg = trial
                    best_rec = rec
                    cur_val = val
                    improved_in_round = True
                    history.append(rec)
                    print(f"  >>> NEW BEST {best_score:.2f} ({param}={val})", flush=True)
        if not improved_in_round:
            break

    return best_cfg, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--dev-cache", type=Path, default=Path("/tmp/wb_dev_samples.json"))
    parser.add_argument("--controls-cache", type=Path, default=Path("/tmp/wb_dev_controls.json"))
    parser.add_argument("--mode", choices=["ablate", "hillclimb", "both"], default="both")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/wb_hillclimb_v2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runner = FastRunner(
        args.inputs, args.dev_cache, args.controls_cache, args.device, args.batch_size
    )

    summary = {}
    if args.mode in ("ablate", "both"):
        print("=== CIRCUIT ABLATIONS V2 (DISJOINT DEV SPLIT) ===", flush=True)
        summary["ablations"] = run_ablations(runner)
        (args.out_dir / "ablations.json").write_text(json.dumps(summary["ablations"], indent=2))

    if args.mode in ("hillclimb", "both"):
        print("\n=== COORDINATE-ASCENT HILLCLIMB V2 (DISJOINT DEV SPLIT) ===", flush=True)
        best_cfg, history = hillclimb(runner, CircuitConfig(), rounds=args.rounds)
        summary["best_config"] = asdict(best_cfg)
        summary["hillclimb_history"] = history
        (args.out_dir / "best_config.json").write_text(json.dumps(asdict(best_cfg), indent=2))
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        tensors = compile_weights(runner.analyzer, best_cfg)
        save_safetensors(tensors, args.out_dir / "best_model.safetensors")
        print(f"\nSaved best config & checkpoint to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
