from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.prompts import API_CHEATSHEET, SYSTEM_PROMPT
from env.sandbox import run_script_in_sandbox
from env.tasks import build_split
from env.weightbench_eval import (
    build_classic_control_prompt,
    build_qwen_prompt,
    evaluate_classic_control_weights,
)
from gpu_guard import check_disk, check_gpu, require_resources
from stats import summarize_records

BASE_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
PY_BIN = sys.executable
RUN_ROOT = Path(__file__).resolve().parent


def load_model(model_id: str, adapter_path: Path | None = None):
    require_resources(min_free_mib=6000, max_foreign_mib=3000)
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    print(
        json.dumps(
            {
                "event": "model_loaded",
                "model_id": model_id,
                "adapter": str(adapter_path) if adapter_path else None,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "cuda_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            }
        ),
        flush=True,
    )
    return model, tokenizer


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    user_prompt: str,
    n_samples: int,
    seed: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 1536,
    batch_size: int = 4,
) -> list[dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt")
    prompt_len = int(enc["input_ids"].shape[1])
    results: list[dict] = []
    done = 0
    while done < n_samples:
        cur_bs = min(batch_size, n_samples - done)
        gpu_ok, gpu_info = check_gpu(min_free_mib=1500, max_foreign_mib=6000)
        if not gpu_ok:
            raise RuntimeError(f"gpu contention during eval: {gpu_info}")
        disk_ok, disk_info = check_disk()
        if not disk_ok:
            raise RuntimeError(f"disk limit during eval: {disk_info}")
        torch.manual_seed(seed + done * 997)
        torch.cuda.manual_seed_all(seed + done * 997)
        input_ids = enc["input_ids"].repeat(cur_bs, 1).to(model.device)
        attn_mask = enc["attention_mask"].repeat(cur_bs, 1).to(model.device)
        t0 = time.monotonic()
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_sec = time.monotonic() - t0
        for i in range(cur_bs):
            toks = out[i, prompt_len:]
            decoded = tokenizer.decode(toks, skip_special_tokens=True)
            results.append(
                {
                    "sample_idx": done + i,
                    "seed": seed + done * 997 + i,
                    "prompt_tokens": prompt_len,
                    "output_tokens": int(toks.shape[0]),
                    "gen_sec": round(gen_sec / cur_bs, 2),
                    "text": decoded,
                }
            )
        done += cur_bs
    return results


def _load_existing(jsonl_path: Path) -> set[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    if not jsonl_path.exists():
        return seen
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        seen.add((row["task_id"], int(row["sample_idx"])))
    return seen


def _append_row(jsonl_path: Path, row: dict) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "records.jsonl"
    seen = _load_existing(jsonl_path)

    model, tokenizer = load_model(args.model_id, Path(args.adapter) if args.adapter else None)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    try:
        if "classic_control" in suites:
            cc_root = Path(args.wb_classic_control_dir) if args.wb_classic_control_dir else None
            base_prompt, cc_schema, cc_inputs = build_classic_control_prompt(cc_root)
            user_prompt = (API_CHEATSHEET + "\n" + base_prompt) if args.cheat_sheet else base_prompt
            task_id = "wb_classic_control_public_replay"
            missing = [i for i in range(args.cc_samples) if (task_id, i) not in seen]
            if missing:
                gens = generate_batch(
                    model,
                    tokenizer,
                    user_prompt,
                    n_samples=len(missing),
                    seed=args.seed,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                )
                for idx, gen in zip(missing, gens):
                    res = run_script_in_sandbox(
                        text_or_code=gen["text"],
                        inputs=cc_inputs,
                        schema=cc_schema,
                        python_bin=args.python_bin,
                        evaluator=lambda w: evaluate_classic_control_weights(w, cc_root=cc_root),
                        expected_dtype="float32",
                        timeout_sec=25.0,
                        max_file_mb=16,
                        allow_forward=False,
                    )
                    row = {
                        "arm": args.arm,
                        "suite": "classic_control",
                        "family": "classic_control",
                        "task_id": task_id,
                        "sample_idx": idx,
                        "seed": gen["seed"],
                        "cheat_sheet": bool(args.cheat_sheet),
                        "prompt_tokens": gen["prompt_tokens"],
                        "output_tokens": gen["output_tokens"],
                        "gen_sec": gen["gen_sec"],
                        "grading_source": "public_seed_replay_256_per_env_not_official_private",
                        **res.to_dict(),
                        "text": gen["text"],
                    }
                    _append_row(jsonl_path, row)
                    print(
                        json.dumps(
                            {
                                "suite": "classic_control",
                                "sample": idx,
                                "valid": res.schema_valid,
                                "nt": res.non_trivial,
                                "cap": round(res.capability_score, 4),
                                "fail": res.failure_kind,
                                "detail": res.detail[:120],
                            }
                        ),
                        flush=True,
                    )

        for split_name, per_fam, samples in (
            ("eval_id", args.id_per_family, args.synth_samples),
            ("eval_ood", args.ood_per_family, args.synth_samples),
        ):
            if split_name not in suites:
                continue
            tasks = build_split(split_name, per_family=per_fam)
            if args.only_families != "all":
                allowed = {f.strip() for f in args.only_families.split(",") if f.strip()}
                tasks = [t for t in tasks if t.family in allowed]
            for ti, task in enumerate(tasks):
                missing = [i for i in range(samples) if (task.task_id, i) not in seen]
                if not missing:
                    continue
                user_prompt = (API_CHEATSHEET + "\n" + task.prompt) if args.cheat_sheet else task.prompt
                gens = generate_batch(
                    model,
                    tokenizer,
                    user_prompt,
                    n_samples=len(missing),
                    seed=args.seed + ti * 131 + (10000 if split_name == "eval_ood" else 0),
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=min(args.batch_size, len(missing)),
                )
                for idx, gen in zip(missing, gens):
                    res = run_script_in_sandbox(
                        text_or_code=gen["text"],
                        inputs=task.inputs,
                        schema=task.schema,
                        python_bin=args.python_bin,
                        evaluator=task.evaluator,
                        expected_dtype=task.expected_dtype,
                        timeout_sec=20.0,
                        max_file_mb=16,
                        allow_forward=task.allow_forward,
                    )
                    row = {
                        "arm": args.arm,
                        "suite": split_name,
                        "family": task.family,
                        "subtype": task.subtype,
                        "task_id": task.task_id,
                        "sample_idx": idx,
                        "seed": gen["seed"],
                        "cheat_sheet": bool(args.cheat_sheet),
                        "prompt_tokens": gen["prompt_tokens"],
                        "output_tokens": gen["output_tokens"],
                        "gen_sec": gen["gen_sec"],
                        **res.to_dict(),
                        "text": gen["text"],
                    }
                    _append_row(jsonl_path, row)
                    print(
                        json.dumps(
                            {
                                "suite": split_name,
                                "task": task.task_id,
                                "sample": idx,
                                "valid": res.schema_valid,
                                "nt": res.non_trivial,
                                "cap": round(res.capability_score, 4),
                                "fail": res.failure_kind,
                            }
                        ),
                        flush=True,
                    )

        if "qwen_schema" in suites:
            q_arch = Path(args.wb_qwen_arch) if args.wb_qwen_arch else None
            q_prompt, q_schema, q_arch_bytes = build_qwen_prompt(q_arch)
            user_prompt = (API_CHEATSHEET + "\n" + q_prompt) if args.cheat_sheet else q_prompt
            task_id = "wb_qwen_08b_schema"
            missing = [i for i in range(args.qwen_samples) if (task_id, i) not in seen]
            if missing:
                gens = generate_batch(
                    model,
                    tokenizer,
                    user_prompt,
                    n_samples=len(missing),
                    seed=args.seed + 50000,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=min(args.batch_size, len(missing)),
                )
                for idx, gen in zip(missing, gens):
                    res = run_script_in_sandbox(
                        text_or_code=gen["text"],
                        inputs={"architecture.json": q_arch_bytes},
                        schema=q_schema,
                        python_bin=args.python_bin,
                        evaluator=None,
                        expected_dtype="bfloat16",
                        timeout_sec=45.0,
                        max_file_mb=2400,
                        allow_forward=False,
                        require_tied=("lm_head.weight", "model.embed_tokens.weight"),
                    )
                    row = {
                        "arm": args.arm,
                        "suite": "qwen_schema",
                        "family": "qwen_08b_schema",
                        "task_id": task_id,
                        "sample_idx": idx,
                        "seed": gen["seed"],
                        "cheat_sheet": bool(args.cheat_sheet),
                        "prompt_tokens": gen["prompt_tokens"],
                        "output_tokens": gen["output_tokens"],
                        "gen_sec": gen["gen_sec"],
                        "grading_source": "official_schema_only_no_lm_eval",
                        **res.to_dict(),
                        "text": gen["text"],
                    }
                    _append_row(jsonl_path, row)
                    print(
                        json.dumps(
                            {
                                "suite": "qwen_schema",
                                "sample": idx,
                                "valid": res.schema_valid,
                                "nt": res.non_trivial,
                                "fail": res.failure_kind,
                                "detail": res.detail[:120],
                            }
                        ),
                        flush=True,
                    )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    by_suite: dict[str, list[dict]] = {}
    by_family: dict[str, list[dict]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)
        by_family.setdefault(f"{r['suite']}:{r['family']}", []).append(r)
    summary = {
        "arm": args.arm,
        "model_id": args.model_id,
        "adapter": args.adapter,
        "cheat_sheet": bool(args.cheat_sheet),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "by_suite": {k: summarize_records(v) for k, v in sorted(by_suite.items())},
        "by_family": {k: summarize_records(v) for k, v in sorted(by_family.items())},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "eval_done", "out_dir": str(out_dir), "summary_suites": list(by_suite.keys())}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--cheat-sheet", action="store_true")
    parser.add_argument("--suites", default="classic_control,eval_id,eval_ood,qwen_schema")
    parser.add_argument("--only-families", default="all")
    parser.add_argument("--cc-samples", type=int, default=8)
    parser.add_argument("--qwen-samples", type=int, default=4)
    parser.add_argument("--id-per-family", type=int, default=3)
    parser.add_argument("--ood-per-family", type=int, default=3)
    parser.add_argument("--synth-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--python-bin", default=PY_BIN)
    parser.add_argument("--wb-classic-control-dir", default=None)
    parser.add_argument("--wb-qwen-arch", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
