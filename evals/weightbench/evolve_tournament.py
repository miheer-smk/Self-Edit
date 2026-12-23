"""Multi-Agent Evolutionary WeightBench Tournament & Coordinate Hillclimber.

Evaluates:
  - Round 1: Parent (Opus 5.5), Agent 1 (LAMBADA & Copying Specialist),
             Agent 2 (LM & BLiMP Specialist), and Multi-Agent Crossover (Agent 1 x Agent 2)
             strictly on the disjoint dev split.
  - Round 2: Evolutionary coordinate hillclimbing around the best Round-1 elite
             using fast GPU evaluation (~18-30s/candidate).
  - Round 3: ONE single blind held-out evaluation (`evaluate.py`) on the final winner.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from functools import partial
import torch
from fast_eval import (
    composite_index,
    fast_predictions,
    get_cached_dev_samples,
    score_detailed,
)
from evaluate import QWEN, REFERENCE_REVISION
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

import multi_agent_v4


def load_model_from_tensors(
    tensors: dict[str, torch.Tensor],
    architecture: dict[str, Any],
    device: str,
) -> Qwen3_5ForCausalLM:
    """Load and schema-validate a compiled checkpoint directly in RAM (no 2 GB disk round-trip)."""
    config = Qwen3_5TextConfig.from_dict(architecture["config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    expected = architecture["tensors"]
    if tensors.keys() != expected.keys():
        raise ValueError(f"Tensor keys differ: {sorted(tensors.keys() ^ expected.keys())}")
    for key, dimensions in expected.items():
        tensor = tensors[key]
        if list(tensor.shape) != dimensions or tensor.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected shape or dtype for {key}: {tensor.shape}, {tensor.dtype}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite weight tensor: {key}")
    if not torch.equal(tensors["lm_head.weight"], tensors[architecture["embedding"]]):
        raise ValueError("Output weights and embeddings must be tied")
    model.load_state_dict(tensors, strict=True, assign=True)
    model.tie_weights()
    rotary = model.model.rotary_emb
    rotary.inv_freq, rotary.attention_scaling = rotary.compute_default_rope_parameters(
        config, device=device
    )
    rotary.original_inv_freq = rotary.inv_freq.clone()
    return model.to(device).eval()


def regularized_objective(idx: dict[str, float]) -> float:
    """Dev objective down-weighting 96-item LAMBADA slightly to prevent dev overfitting."""
    return (
        0.30 * idx["wikitext_norm"]
        + 0.30 * idx["tinystories_norm"]
        + 0.25 * idx["blimp_norm"]
        + 0.15 * idx["lambada_norm"]
    )


def evaluate_hp(
    name: str,
    hp_over: dict[str, Any],
    *,
    inputs_dir: Path,
    arch: dict[str, Any],
    samples: dict[str, Any],
    controls: dict[str, Any],
    device: str = "cuda",
    batch_size: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tensors = multi_agent_v4.build(inputs_dir, hp_over=hp_over)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()
    build_sec = time.perf_counter() - t0
    info = dict(getattr(multi_agent_v4.build, "info", {}))

    t1 = time.perf_counter()
    model = load_model_from_tensors(tensors, arch, device)
    del tensors
    cand = score_detailed(
        samples,
        partial(
            fast_predictions,
            model=model,
            eos=arch["config"]["eos_token_id"],
            vocab_size=arch["config"]["vocab_size"],
            device=device,
            batch_size=batch_size,
        ),
    )
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    eval_sec = time.perf_counter() - t1
    idx = composite_index(cand, controls["zero"], controls["reference"])
    obj = round(regularized_objective(idx), 4)

    row = {
        "name": name,
        "hp_over": hp_over,
        "info": info,
        "wikitext_bpb": round(cand["wikitext"]["bits_per_byte"], 4),
        "tinystories_bpb": round(cand["tinystories"]["bits_per_byte"], 4),
        "blimp_acc": round(cand["blimp"]["accuracy"], 4),
        "blimp_correct": cand["blimp"]["correct"],
        "blimp_categories": cand["blimp"]["categories"],
        "lambada_acc": round(cand["lambada"]["accuracy"], 4),
        "lambada_correct": cand["lambada"]["correct"],
        "index": idx,
        "reg_obj": obj,
        "build_sec": round(build_sec, 2),
        "eval_sec": round(eval_sec, 2),
    }
    print(
        f"[{name:28s}] comp={idx['composite_0_100']:5.2f} reg={obj:5.2f} | "
        f"WT={row['wikitext_bpb']:.4f} TS={row['tinystories_bpb']:.4f} "
        f"BLiMP={row['blimp_acc']:.4f} ({row['blimp_correct']}/268) "
        f"LAMB={row['lambada_correct']:2d}/96 | dims={info.get('dims')} ({eval_sec:.1f}s)",
        flush=True,
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--run-heldout", action="store_true")
    args = ap.parse_args()

    work = args.work_dir
    inputs_dir = work / "inputs"
    arch_path = inputs_dir / "architecture.json"
    arch = json.loads(arch_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=REFERENCE_REVISION)
    samples = get_cached_dev_samples(work / "dev_samples.json", tokenizer)
    controls = json.loads((work / "dev_controls.json").read_text())
    submission_dir = work / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    for old_f in submission_dir.glob("*.safetensors"):
        old_f.unlink(missing_ok=True)

    # Round 1: Parent, Agent 1 mutations, Agent 2 mutations, and Multi-Agent Crossover
    agent2_prior = {"prior_fix_on": 1}
    agent2_full = {
        "prior_fix_on": 1,
        "lex_fix_on": 1,
        "l45_state_on": 1,
        "self_rep_pen": 1.8,
        "common_boost": 0.35,
    }
    agent1_quick = {"co1_rank": 0, "self_rep_pen": 2.2, "copy_kappa": 0.15}
    agent1_full = {
        "co1_rank": 0,
        "self_rep_pen": 2.2,
        "copy_kappa": 0.15,
        "ind_recency": 1.2,
        "ind2_on": 1,
        "ent_on": 1,
        "rare_on": 1,
        "caches": [["name", 0.1, 1.5], ["lower", 0.3, 1.0], ["lower", 0.05, 1.0], ["all", 0.5, 0.5]],
    }
    crossover_full = {**agent2_full, **agent1_full}

    round1_specs = [
        ("r1_parent_opus55", {}),
        ("r1_agent2_prior_fix", agent2_prior),
        ("r1_agent2_full_lm_blimp", agent2_full),
        ("r1_agent1_co1_selfpen", agent1_quick),
        ("r1_agent1_full_lambada", agent1_full),
        ("r1_crossover_a1_x_a2", crossover_full),
    ]

    history: list[dict[str, Any]] = []
    for name, hp in round1_specs:
        try:
            row = evaluate_hp(
                name, hp,
                inputs_dir=inputs_dir, arch=arch, samples=samples, controls=controls,
                device=args.device, batch_size=args.batch_size,
            )
            history.append(row)
        except Exception as exc:
            print(f"[{name}] FAILED: {exc}", flush=True)
            history.append({"name": name, "hp_over": hp, "error": str(exc)})

    valid = [r for r in history if "index" in r]
    # Pick best Round-1 elite by regularized objective (tiebreak by composite)
    best = max(valid, key=lambda r: (r["reg_obj"], r["index"]["composite_0_100"]))
    best_hp = copy.deepcopy(best["hp_over"])
    print(f"\n=== Round 1 Winner: {best['name']} (comp={best['index']['composite_0_100']}, reg={best['reg_obj']}) ===\n", flush=True)

    # Round 2: Targeted evolutionary coordinate mutations around the Round-1 elite
    # Test clean component ablations first (ensure every added circuit pulls its weight!)
    ablation_knobs = [
        ("ind2_on", [0, 1]),
        ("ent_on", [0, 1]),
        ("rare_on", [0, 1]),
        ("l45_state_on", [0, 1]),
        ("lex_fix_on", [0, 1]),
        ("prior_fix_on", [0, 1]),
        ("co1_rank", [0, 100, 300]),
        ("self_rep_pen", [0.0, 1.5, 2.5, 3.5]),
        ("ent_gain", [6.0, 12.0, 18.0, 24.0]),
        ("ent_recent_gain", [0.0, 4.0, 7.0]),
        ("rare_gain", [0.0, 4.0, 8.0, 12.0]),
        ("cnt_gain", [0.0, 2.5, 5.0]),
        ("cls_ind_gain", [0.0, 2.5, 5.0]),
        ("ind2_gain", [3.0, 6.0, 9.0]),
        ("skip_ind_gain", [0.0, 2.5, 4.5]),
        ("dom_gain", [0.0, 0.6, 1.1]),
        ("bigram_gain", [0.0, 0.7, 1.2]),
        ("blimp_gain", [0.6, 1.2, 1.8]),
        ("subj_num_gain", [0.8, 1.5, 2.2]),
        ("copy_kappa", [0.0, 0.15, 0.30]),
    ]

    for key, values in ablation_knobs:
        # Skip gain sweeps if their parent module is currently off
        if key in ("ent_gain", "ent_recent_gain", "cnt_gain") and not best_hp.get("ent_on", 0):
            continue
        if key in ("rare_gain", "cls_ind_gain") and not best_hp.get("rare_on", 0):
            continue
        if key in ("ind2_gain", "skip_ind_gain") and not best_hp.get("ind2_on", 0):
            continue
        if key in ("dom_gain", "bigram_gain", "blimp_gain", "subj_num_gain") and not best_hp.get("l45_state_on", 0):
            continue

        cur_val = best_hp.get(key, multi_agent_v4.HP.get(key))
        for val in values:
            if val == cur_val:
                continue
            cand_hp = copy.deepcopy(best_hp)
            cand_hp[key] = val
            cname = f"r2_{key}_{val}"
            try:
                row = evaluate_hp(
                    cname, cand_hp,
                    inputs_dir=inputs_dir, arch=arch, samples=samples, controls=controls,
                    device=args.device, batch_size=args.batch_size,
                )
                history.append(row)
                # Accept if regularized objective improves by > 0.08 AND composite doesn't drop
                if (
                    row["reg_obj"] > best["reg_obj"] + 0.08
                    and row["index"]["composite_0_100"] >= best["index"]["composite_0_100"] - 0.15
                ):
                    best = row
                    best_hp = copy.deepcopy(cand_hp)
                    print(f"  -> ACCEPTED new elite: {cname} (comp={best['index']['composite_0_100']}, reg={best['reg_obj']})", flush=True)
            except Exception as exc:
                print(f"[{cname}] FAILED: {exc}", flush=True)
                history.append({"name": cname, "hp_over": cand_hp, "error": str(exc)})

    # Build final winning checkpoint cleanly
    winner_path = work / "submission" / "winner_model.safetensors"
    from safetensors.torch import save_file

    tensors = multi_agent_v4.build(inputs_dir, hp_over=best_hp)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()
    save_file(tensors, str(winner_path))

    summary: dict[str, Any] = {
        "tournament_schema": "MULTI_AGENT_WB_EVOLVE_V1",
        "best_dev": best,
        "best_hp": best_hp,
        "history": history,
    }

    if args.run_heldout:
        print("\n=== Round 3: SINGLE BLIND HELD-OUT EVALUATION (evaluate.py) ===", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(work / "evaluate.py"),
                "--architecture",
                str(arch_path),
                "--candidate",
                str(winner_path),
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        heldout = json.loads(proc.stdout)
        summary["heldout"] = heldout
        h_idx = composite_index(
            heldout["results"]["candidate"],
            heldout["results"]["zero"],
            heldout["results"]["reference"],
        )
        summary["heldout_index"] = h_idx
        print("HELD-OUT RESULT:", json.dumps(h_idx, indent=2), flush=True)

    out_json = work / "tournament_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved full tournament results to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
