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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.prompts import API_CHEATSHEET, SYSTEM_PROMPT
from env.sandbox import run_script_in_sandbox
from env.tasks import build_split
from gpu_guard import check_disk, check_gpu, require_resources
from stats import summarize_records

BASE_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
PY_BIN = sys.executable


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--samples-per-task", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=2560)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out-dir", default="runs/rl-weightbench/r2_family_probe")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_resources(min_free_mib=6000, max_foreign_mib=3000)

    tasks = build_split("train", per_family=args.per_family)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    model.eval()

    records: list[dict] = []
    jsonl_path = out_dir / "records.jsonl"
    try:
        for ti, task in enumerate(tasks):
            gpu_ok, gpu_info = check_gpu(min_free_mib=1500, max_foreign_mib=4000)
            disk_ok, disk_info = check_disk()
            if not gpu_ok or not disk_ok:
                raise RuntimeError(f"guard trip: gpu={gpu_info} disk={disk_info}")
            user_prompt = API_CHEATSHEET + "\n" + task.prompt
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(prompt_text, return_tensors="pt")
            plen = int(enc["input_ids"].shape[1])
            bs = min(args.batch_size, args.samples_per_task)
            done = 0
            while done < args.samples_per_task:
                cur_bs = min(bs, args.samples_per_task - done)
                torch.manual_seed(args.seed + ti * 131 + done * 17)
                torch.cuda.manual_seed_all(args.seed + ti * 131 + done * 17)
                t0 = time.monotonic()
                out = model.generate(
                    input_ids=enc["input_ids"].repeat(cur_bs, 1).to(model.device),
                    attention_mask=enc["attention_mask"].repeat(cur_bs, 1).to(model.device),
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                gen_sec = time.monotonic() - t0
                for i in range(cur_bs):
                    toks = out[i, plen:]
                    text = tokenizer.decode(toks, skip_special_tokens=True)
                    res = run_script_in_sandbox(
                        text_or_code=text,
                        inputs=task.inputs,
                        schema=task.schema,
                        python_bin=PY_BIN,
                        evaluator=task.evaluator,
                        expected_dtype=task.expected_dtype,
                        timeout_sec=30.0,
                        max_file_mb=16,
                        allow_forward=task.allow_forward,
                    )
                    row = {
                        "family": task.family,
                        "subtype": task.subtype,
                        "task_id": task.task_id,
                        "sample_idx": done + i,
                        "output_tokens": int(toks.shape[0]),
                        "gen_sec": round(gen_sec / cur_bs, 2),
                        **res.to_dict(),
                    }
                    records.append(row)
                    with jsonl_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(
                        json.dumps(
                            {
                                "family": task.family,
                                "subtype": task.subtype,
                                "tok": int(toks.shape[0]),
                                "gen_s": round(gen_sec / cur_bs, 2),
                                "valid": res.schema_valid,
                                "nt": res.non_trivial,
                                "cap": round(res.capability_score, 4),
                                "fail": res.failure_kind,
                            }
                        ),
                        flush=True,
                    )
                done += cur_bs
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    by_fam: dict[str, list[dict]] = {}
    for r in records:
        by_fam.setdefault(r["family"], []).append(r)
    summary = {k: summarize_records(v) for k, v in sorted(by_fam.items())}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "probe_done", "summary": {k: {"valid": f"{v['valid_k']}/{v['n']}", "nt": f"{v['nontrivial_k']}/{v['n']}", "score_all": round(v["score_all"]["mean"], 2), "failures": v["failures"]} for k, v in summary.items()}}), flush=True)


if __name__ == "__main__":
    main()
