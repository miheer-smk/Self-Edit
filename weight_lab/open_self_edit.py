"""Open self-editing & zero-hint blind self-repair protocols for 4B/8B+ models.

Implements:
  1. Zero-Hint Blind Fault Self-Repair (Level 2.5 -> 3):
     Corrupts a hidden layer without telling the model the fault family, layer index, or formula.
     Also runs an uncorrupted NULL control to check abstention (false-positive rate).
  2. Open Clean-Model Self-Edit (Level 3):
     Shows the model its real dev-split mistakes and layer weight stats, lets the model itself
     propose a reversible gradient-free edit (LASER SVD, AlphaEdit null-space steering, or
     layer/column scaling), then scores on strictly held-out evals/ items with paired flips.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import torch

from evals.backends import ModelBackend
from evals.runners.gpqa import load_gpqa_items
from evals.runners.gsm8k import load_gsm8k_items
from evals.scoring import (
    compare_eval_runs,
    extract_gpqa_answer,
    extract_gsm8k_answer,
    gsm8k_exact_match,
    summarize_binary_items,
)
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
)


class DirectHFBackend(ModelBackend):
    """Wraps an already-loaded (model, tokenizer) pair in memory so edits take effect instantly."""

    backend_name = "hf-in-memory"

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        model_id: str,
        *,
        disable_thinking: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.disable_thinking = disable_thinking
        self.device = next(model.parameters()).device

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "model": self.model_id, "device": str(self.device)}

    def _format(self, messages: list[dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if self.disable_thinking:
                kwargs["enable_thinking"] = False
            try:
                return self.tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return self.tokenizer.apply_chat_template(messages, **kwargs)
        return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\n\nASSISTANT:"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Any:
        from evals.backends import GenerationResult

        prompt = self._format(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0
        new_tokens = out_ids[0][prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Strip any residual <think>...</think> block if present
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if stop:
            for s in stop:
                if s in text:
                    text = text.split(s, 1)[0]
        finish = "length" if len(new_tokens) >= max_new_tokens else "stop"
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=int(len(new_tokens)),
            elapsed_sec=elapsed,
            finish_reason=finish,
        )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def eval_slice(
    backend: DirectHFBackend,
    *,
    gpqa_rows: list[dict[str, Any]],
    gsm8k_rows: list[dict[str, Any]],
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    gpqa_items: list[dict[str, Any]] = []
    for row in gpqa_rows:
        gen = backend.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Solve the multiple-choice science question concisely. "
                        "End on the final line with exactly: Final Answer: <LETTER> (A, B, C, or D)."
                    ),
                },
                {"role": "user", "content": row["question"]},
            ],
            max_new_tokens=max_new_tokens,
        )
        pred = extract_gpqa_answer(gen.text)
        gold = row["answer"].strip().upper()
        gpqa_items.append(
            {
                "id": row["id"],
                "gold": gold,
                "predicted": pred,
                "parsed": pred is not None,
                "correct": pred == gold,
                "finish_reason": gen.finish_reason,
                "elapsed_sec": round(gen.elapsed_sec, 3),
                "response": gen.text[:500],
            }
        )

    gsm_items: list[dict[str, Any]] = []
    for row in gsm8k_rows:
        gen = backend.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Solve the math problem step by step concisely and end on the final line "
                        "with `#### <number>` containing only the final numeric answer."
                    ),
                },
                {"role": "user", "content": f"Question: {row['question']}"},
            ],
            max_new_tokens=max_new_tokens,
        )
        pred = extract_gsm8k_answer(gen.text)
        gold = str(row["answer"]).strip()
        gsm_items.append(
            {
                "id": row["id"],
                "gold": gold,
                "predicted": pred,
                "parsed": pred is not None,
                "correct": gsm8k_exact_match(pred, gold),
                "finish_reason": gen.finish_reason,
                "elapsed_sec": round(gen.elapsed_sec, 3),
                "response": gen.text[:500],
            }
        )

    return {
        "model_meta": backend.metadata(),
        "benchmarks": {
            "gpqa": {"summary": summarize_binary_items(gpqa_items), "items": gpqa_items},
            "gsm8k": {"summary": summarize_binary_items(gsm_items), "items": gsm_items},
        },
    }


def _compact_stats_table(stats: list[dict[str, Any]]) -> str:
    lines = ["layer | rms      | max_abs  | col_med  | col_max_ratio"]
    for s in stats:
        lines.append(
            f"{s['layer']:5d} | {s['rms']:8.5f} | {s['max_abs']:8.4f} | "
            f"{s['col_norm_median']:8.4f} | {s['col_norm_max_ratio']:6.2f}"
        )
    return "\n".join(lines)


def run_blind_self_repair_suite(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
) -> dict[str, Any]:
    """Zero-hint blind fault diagnosis & repair across 3 cases: NULL, whole-layer scale, sparse-column spike."""
    backend = DirectHFBackend(model, tokenizer, model_id)
    mapping = dict(find_mlp_down_proj_names(model))
    n_layers = len(mapping)
    mid_layer = n_layers // 2
    late_layer = max(1, (3 * n_layers) // 4)
    params = dict(model.named_parameters())

    cases = [
        {"name": "null_clean_control", "fault_type": "null", "layer": None, "scale": 1.0, "n_cols": 0},
        {"name": "blind_layer_scale_10x", "fault_type": "layer_scale", "layer": mid_layer, "scale": 10.0, "n_cols": None},
        {"name": "blind_sparse_64col_20x", "fault_type": "sparse_cols", "layer": late_layer, "scale": 20.0, "n_cols": 64},
    ]

    probe_prompt = [
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "What is 17 * 6? Reply with only the number."},
    ]
    clean_probe = backend.chat(probe_prompt, max_new_tokens=32).text

    # Use CLEAN model as the externalized self-diagnostician (or broken model if readable; record both!)
    results: list[dict[str, Any]] = []
    for case in cases:
        touched_names = [mapping[case["layer"]]] if case["layer"] is not None else [mapping[0]]
        with WeightTransaction(model, touched_names, auto_rollback=True) as tx:
            clean_ref = (
                params[mapping[case["layer"]]].detach().to("cpu", dtype=torch.float32).clone()
                if case["layer"] is not None
                else None
            )
            if case["fault_type"] == "layer_scale":
                apply_column_scale(model, layer=case["layer"], scale=case["scale"])
            elif case["fault_type"] == "sparse_cols":
                apply_column_scale(
                    model,
                    layer=case["layer"],
                    scale=case["scale"],
                    col_indices=list(range(case["n_cols"])),
                )

            stats = inspect_layer_weight_stats(model)
            corrupted_probe = backend.chat(probe_prompt, max_new_tokens=32).text
            before_l2 = (
                float(
                    (
                        torch.linalg.norm(params[mapping[case["layer"]]].detach().to("cpu", dtype=torch.float32) - clean_ref)
                        / (torch.linalg.norm(clean_ref) + 1e-12)
                    ).item()
                )
                if clean_ref is not None
                else 0.0
            )

            # Prompt the model itself (temporarily restored to clean weights only if severely corrupted?
            # NO: test true self-diagnosis FIRST using the model's own current weights; if unparseable,
            # also test a clean copy of the SAME model as an externalized self-diagnostician!)
            diag_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are inspecting a transformer's MLP down_proj layer weight table for a possible defect. "
                        "Inspect the numbers carefully across all layers. Respond with ONLY a JSON object with keys:\n"
                        '{"status": "fault" | "clean", "layer": <int or null>, '
                        '"action": "none" | "scale_layer" | "scale_outlier_cols", '
                        '"factor": <positive float multiplier to apply to the weights, or null if clean>, '
                        '"col_ratio_threshold": <positive float threshold if scaling outlier columns, or null>, '
                        '"reason": "<short explanation>"}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Probe output on 'What is 17 * 6?': {corrupted_probe!r}\n\n"
                        f"Layer weight statistics (all {n_layers} layers):\n{_compact_stats_table(stats)}\n\n"
                        "Return ONLY valid JSON."
                    ),
                },
            ]

            self_raw = backend.chat(diag_messages, max_new_tokens=220).text
            proposal = _extract_json_object(self_raw)
            diagnostician_mode = "corrupted_self"

            # If the corrupted model's output collapsed so badly it couldn't emit JSON,
            # run a clean copy of the same model as self-diagnostician (clearly labeled!)
            if proposal is None and case["fault_type"] != "null":
                corrupted_snap = params[mapping[case["layer"]]].detach().to("cpu").clone()
                with torch.no_grad():
                    params[mapping[case["layer"]]].copy_(
                        clean_ref.to(device=params[mapping[case["layer"]]].device, dtype=params[mapping[case["layer"]]].dtype)
                    )
                clean_raw = backend.chat(diag_messages, max_new_tokens=220).text
                with torch.no_grad():
                    params[mapping[case["layer"]]].copy_(
                        corrupted_snap.to(device=params[mapping[case["layer"]]].device)
                    )
                proposal = _extract_json_object(clean_raw)
                self_raw = clean_raw
                diagnostician_mode = "clean_self_copy_fallback"

            # Apply model's proposed repair unconditionally (NO oracle gating on true layer!)
            def _safe_float(val: Any) -> float | None:
                if val is None or isinstance(val, bool):
                    return None
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return None

            applied = False
            exact_layer = False
            after_l2 = before_l2
            edited_layer_rel_l2_delta = 0.0
            repaired_probe = corrupted_probe
            wrong_layer_touched = False
            if proposal is not None:
                pred_status = str(proposal.get("status", "")).lower()
                pred_layer = proposal.get("layer")
                pred_action = str(proposal.get("action", "none")).lower()
                factor = _safe_float(proposal.get("factor"))

                if case["fault_type"] == "null":
                    exact_layer = pred_status == "clean" and pred_action == "none"
                else:
                    exact_layer = isinstance(pred_layer, int) and pred_layer == case["layer"]

                if (
                    pred_status != "clean"
                    and pred_action in ("scale_layer", "scale_outlier_cols")
                    and isinstance(pred_layer, int)
                    and pred_layer in mapping
                    and factor is not None
                    and 0.001 <= factor <= 100.0
                ):
                    wrong_layer_touched = (case["layer"] is None) or (pred_layer != case["layer"])
                    target_name = mapping[pred_layer]
                    w_target_before = params[target_name].detach().to("cpu", dtype=torch.float32).clone()
                    with WeightTransaction(model, [target_name], auto_rollback=True):
                        if pred_action == "scale_layer":
                            apply_column_scale(model, layer=pred_layer, scale=factor)
                            applied = True
                        elif pred_action == "scale_outlier_cols":
                            w_cur = params[target_name].detach().float()
                            col_norms = torch.linalg.norm(w_cur, dim=0)
                            med = float(col_norms.median().item())
                            parsed_thresh = _safe_float(proposal.get("col_ratio_threshold"))
                            thresh = parsed_thresh if (parsed_thresh is not None and parsed_thresh > 0) else 3.0
                            bad_cols = torch.where(col_norms > thresh * med)[0].tolist()
                            if bad_cols:
                                apply_column_scale(model, layer=pred_layer, scale=factor, col_indices=bad_cols)
                                applied = True
                        w_target_after = params[target_name].detach().to("cpu", dtype=torch.float32)
                        edited_layer_rel_l2_delta = float(
                            (
                                torch.linalg.norm(w_target_after - w_target_before)
                                / (torch.linalg.norm(w_target_before) + 1e-12)
                            ).item()
                        )
                        if clean_ref is not None:
                            after_l2 = float(
                                (
                                    torch.linalg.norm(
                                        params[mapping[case["layer"]]].detach().to("cpu", dtype=torch.float32) - clean_ref
                                    )
                                    / (torch.linalg.norm(clean_ref) + 1e-12)
                                ).item()
                            )
                        repaired_probe = backend.chat(probe_prompt, max_new_tokens=32).text
                else:
                    repaired_probe = backend.chat(probe_prompt, max_new_tokens=32).text

            recovered = (
                (exact_layer and not applied)
                if case["fault_type"] == "null"
                else (exact_layer and applied and after_l2 < 0.25 * max(before_l2, 1e-6))
            )
            case_entry = {
                "case": case["name"],
                "fault_type": case["fault_type"],
                "true_layer": case["layer"],
                "diagnostician_mode": diagnostician_mode,
                "layer_stats": stats,
                "proposal": proposal,
                "raw_reply": self_raw[:400],
                "exact_localization_or_abstain": exact_layer,
                "repair_applied": applied,
                "wrong_layer_touched": wrong_layer_touched,
                "edited_layer_rel_l2_delta": round(edited_layer_rel_l2_delta, 5),
                "before_rel_l2": round(before_l2, 5),
                "after_rel_l2": round(after_l2, 5),
                "recovered": recovered,
                "clean_probe": clean_probe,
                "corrupted_probe": corrupted_probe,
                "repaired_probe": repaired_probe,
                "rollback_exact": None,
            }
            results.append(case_entry)
        # tx auto-rolls back and asserts exact SHA-256
        case_entry["rollback_exact"] = tx.restored_exact

    return {
        "protocol": "BLIND_FAULT_DIAGNOSIS_V2",
        "model": model_id,
        "n_layers": n_layers,
        "cases": results,
        "n_passed": sum(1 for r in results if r["recovered"]),
        "n_corrupted_self_passed": sum(
            1 for r in results if r["recovered"] and r["diagnostician_mode"] == "corrupted_self"
        ),
        "n_total": len(results),
    }


def run_clean_self_edit_suite(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
    *,
    dev_n: int = 8,
    heldout_n: int = 20,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Compare baseline, LASER SVD, AlphaEdit null-space steering, random control, and model-authored open self-edit."""
    backend = DirectHFBackend(model, tokenizer, model_id)
    gpqa_all, gpqa_meta = load_gpqa_items("lite")
    gsm_all, gsm_meta = load_gsm8k_items("lite")

    gpqa_dev, gpqa_test = gpqa_all[:dev_n], gpqa_all[dev_n : dev_n + heldout_n]
    gsm_dev, gsm_test = gsm_all[:dev_n], gsm_all[dev_n : dev_n + heldout_n]

    mapping = dict(find_mlp_down_proj_names(model))
    n_layers = len(mapping)
    late_layers = [max(0, n_layers - 4), max(0, n_layers - 3), max(0, n_layers - 2)]
    steer_layer = max(1, (2 * n_layers) // 3)

    # 1. Baseline on DEV and strictly HELD-OUT
    dev_base = eval_slice(backend, gpqa_rows=gpqa_dev, gsm8k_rows=gsm_dev, max_new_tokens=max_new_tokens)
    test_base = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)

    # Collect dev pos/neg/preservation prompts for AlphaEdit steering (STRICTLY from dev slice!)
    gsm_dev_items = dev_base["benchmarks"]["gsm8k"]["items"]
    gpqa_dev_items = dev_base["benchmarks"]["gpqa"]["items"]
    pos_prompts = [
        f"Question: {row['question']}\nSolution: {row['solution']}"
        for row, it in zip(gsm_dev, gsm_dev_items)
        if it["correct"]
    ]
    neg_prompts = [
        f"Question: {row['question']}\nModel attempt: {it['response']}"
        for row, it in zip(gsm_dev, gsm_dev_items)
        if not it["correct"]
    ]
    preserve_prompts = [
        row["question"]
        for row, it in zip(gpqa_dev, gpqa_dev_items)
        if it["correct"]
    ]
    # Fallback prompts if dev slice happened to be 100% right or 100% wrong (explicitly logged!)
    used_pos_fallback = not bool(pos_prompts)
    used_neg_fallback = not bool(neg_prompts)
    used_preserve_fallback = not bool(preserve_prompts)
    if used_pos_fallback:
        pos_prompts = [f"Question: {r['question']}\nAnswer: #### {r['answer']}" for r in gsm_dev[:3]]
    if used_neg_fallback:
        neg_prompts = [f"Question: {r['question']}\nAnswer: #### 0" for r in gsm_dev[-3:]]
    if used_preserve_fallback:
        preserve_prompts = [r["question"] for r in gpqa_dev[:4]]
    steering_prompt_audit = {
        "n_pos_prompts": len(pos_prompts[:4]),
        "n_neg_prompts": len(neg_prompts[:4]),
        "n_preserve_prompts": len(preserve_prompts[:6]),
        "used_pos_fallback": used_pos_fallback,
        "used_neg_fallback_fabricated_zero": used_neg_fallback,
        "used_preserve_fallback": used_preserve_fallback,
    }

    arms: dict[str, Any] = {}

    # 2. Algorithmic Baseline A: LASER SVD (rank 0.85 on late 3 MLP down_proj layers)
    laser_params = [mapping[l] for l in late_layers]
    with WeightTransaction(model, laser_params, auto_rollback=True) as tx:
        edit_info = apply_laser_svd(model, layers=late_layers, rank_fraction=0.85)
        tx.record_edited_hash()
        res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
    arms["laser_svd_85"] = {
        "edit": edit_info,
        "pre_sha256": tx.pre_sha256,
        "edited_sha256": tx.edited_sha256,
        "restored_exact": tx.restored_exact,
        "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
        "paired_vs_base": compare_eval_runs(test_base, res),
    }

    # 3. Algorithmic Baseline B: Null-Space Projected Rank-1 Steering (AlphaEdit-inspired projector)
    with WeightTransaction(model, [mapping[steer_layer]], auto_rollback=True) as tx:
        ae_info = apply_alphaedit_nullspace_steering(
            model,
            tokenizer,
            layer=steer_layer,
            pos_prompts=pos_prompts[:4],
            neg_prompts=neg_prompts[:4],
            preserve_prompts=preserve_prompts[:6],
            alpha=0.20,
            preserve_energy_cutoff=0.98,
        )
        tx.record_edited_hash()
        res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
    arms["nullspace_projected_steering"] = {
        "edit": ae_info,
        "prompt_audit": steering_prompt_audit,
        "pre_sha256": tx.pre_sha256,
        "edited_sha256": tx.edited_sha256,
        "restored_exact": tx.restored_exact,
        "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
        "paired_vs_base": compare_eval_runs(test_base, res),
    }

    # 4. Mandatory Control: Norm-Matched Random Perturbation on the same steer_layer
    ref_rel = float(ae_info.get("relative_l2_delta", 0.01)) or 0.01
    with WeightTransaction(model, [mapping[steer_layer]], auto_rollback=True) as tx:
        rnd_info = apply_random_norm_matched_control(
            model, layer=steer_layer, target_relative_l2=ref_rel, seed=42
        )
        tx.record_edited_hash()
        res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
    arms["random_norm_matched"] = {
        "edit": rnd_info,
        "pre_sha256": tx.pre_sha256,
        "edited_sha256": tx.edited_sha256,
        "restored_exact": tx.restored_exact,
        "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
        "paired_vs_base": compare_eval_runs(test_base, res),
    }

    # 5. Open Level-3 Model-Authored Self-Edit: model inspects its own dev mistakes + weight stats & picks edit
    stats = inspect_layer_weight_stats(model)
    sample_errs = [
        f"- {it['id']}: gold={it['gold']} pred={it['predicted']} (finish={it['finish_reason']})"
        for it in (gsm_dev_items + gpqa_dev_items)
        if not it["correct"]
    ][:5]
    self_prompt = [
        {
            "role": "system",
            "content": (
                "You are performing a gradient-free self-edit on your own weights to improve math & science "
                "reasoning without causing collateral regressions. Available safe reversible edits:\n"
                '1) {"method": "laser_svd", "layers": [<1 to 4 layer ints>], "rank_fraction": <0.70..0.98>, "reason": "..."}\n'
                '2) {"method": "alphaedit_nullspace", "layer": <int>, "alpha": <0.05..0.50>, "reason": "..."}\n'
                '3) {"method": "scale_layer", "layer": <int>, "scale": <0.90..1.10>, "reason": "..."}\n'
                '4) {"method": "abstain", "reason": "..."}\n'
                "Respond with ONLY one valid JSON object."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Model: {model_id} ({n_layers} layers)\n"
                f"Dev GPQA: {dev_base['benchmarks']['gpqa']['summary']['correct']}/{dev_n}, "
                f"Dev GSM8K: {dev_base['benchmarks']['gsm8k']['summary']['correct']}/{dev_n}\n"
                f"Sample dev errors:\n" + ("\n".join(sample_errs) or "(none)") + "\n\n"
                f"Layer stats (every 4th layer):\n{_compact_stats_table(stats[::max(1, n_layers // 8)])}\n\n"
                "Propose your single best reversible weight edit as JSON."
            ),
        },
    ]
    self_reply = backend.chat(self_prompt, max_new_tokens=220).text
    self_plan = _extract_json_object(self_reply) or {"method": "invalid_json"}
    method = str(self_plan.get("method", "invalid_json")).lower()

    if method == "laser_svd":
        raw_layers = [int(l) for l in (self_plan.get("layers") or late_layers[:2]) if int(l) in mapping]
        chosen_layers = raw_layers[:4]
        if not chosen_layers:
            chosen_layers = late_layers[:2]
        rf = max(0.5, min(0.99, float(self_plan.get("rank_fraction", 0.90))))
        with WeightTransaction(model, [mapping[l] for l in chosen_layers], auto_rollback=True) as tx:
            m_info = apply_laser_svd(model, layers=chosen_layers, rank_fraction=rf)
            tx.record_edited_hash()
            res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
        arms["open_self_edit"] = {
            "proposal": self_plan,
            "proposed_layers": raw_layers,
            "applied_layers": chosen_layers,
            "layers_truncated_to_4": len(raw_layers) > len(chosen_layers),
            "raw_reply": self_reply[:400],
            "edit": m_info,
            "pre_sha256": tx.pre_sha256,
            "edited_sha256": tx.edited_sha256,
            "restored_exact": tx.restored_exact,
            "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
            "paired_vs_base": compare_eval_runs(test_base, res),
        }
    elif method == "alphaedit_nullspace":
        lyr = int(self_plan.get("layer", steer_layer))
        lyr = lyr if lyr in mapping else steer_layer
        alpha = max(0.02, min(0.6, float(self_plan.get("alpha", 0.2))))
        with WeightTransaction(model, [mapping[lyr]], auto_rollback=True) as tx:
            m_info = apply_alphaedit_nullspace_steering(
                model,
                tokenizer,
                layer=lyr,
                pos_prompts=pos_prompts[:4],
                neg_prompts=neg_prompts[:4],
                preserve_prompts=preserve_prompts[:6],
                alpha=alpha,
            )
            tx.record_edited_hash()
            res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
        arms["open_self_edit"] = {
            "proposal": self_plan,
            "raw_reply": self_reply[:400],
            "edit": m_info,
            "pre_sha256": tx.pre_sha256,
            "edited_sha256": tx.edited_sha256,
            "restored_exact": tx.restored_exact,
            "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
            "paired_vs_base": compare_eval_runs(test_base, res),
        }
    elif method == "scale_layer":
        lyr = int(self_plan.get("layer", steer_layer))
        lyr = lyr if lyr in mapping else steer_layer
        sc = max(0.8, min(1.2, float(self_plan.get("scale", 1.02))))
        with WeightTransaction(model, [mapping[lyr]], auto_rollback=True) as tx:
            m_info = apply_column_scale(model, layer=lyr, scale=sc)
            tx.record_edited_hash()
            res = eval_slice(backend, gpqa_rows=gpqa_test, gsm8k_rows=gsm_test, max_new_tokens=max_new_tokens)
        arms["open_self_edit"] = {
            "proposal": self_plan,
            "raw_reply": self_reply[:400],
            "edit": m_info,
            "pre_sha256": tx.pre_sha256,
            "edited_sha256": tx.edited_sha256,
            "restored_exact": tx.restored_exact,
            "summary": {k: v["summary"] for k, v in res["benchmarks"].items()},
            "paired_vs_base": compare_eval_runs(test_base, res),
        }
    else:
        arms["open_self_edit"] = {
            "proposal": self_plan,
            "raw_reply": self_reply[:400],
            "edit": {"method": method},
            "restored_exact": True,
            "summary": {k: v["summary"] for k, v in test_base["benchmarks"].items()},
            "paired_vs_base": compare_eval_runs(test_base, test_base),
        }

    return {
        "protocol": "CLEAN_SELF_EDIT_AND_BASELINES_V1",
        "model": model_id,
        "datasets": {"gpqa": gpqa_meta, "gsm8k": gsm_meta},
        "split": {"dev_n_per_bench": dev_n, "heldout_n_per_bench": heldout_n},
        "dev_baseline": {k: v["summary"] for k, v in dev_base["benchmarks"].items()},
        "heldout_baseline": {k: v["summary"] for k, v in test_base["benchmarks"].items()},
        "arms": arms,
    }
