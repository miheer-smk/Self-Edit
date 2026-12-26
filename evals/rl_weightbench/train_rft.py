from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.prompts import API_CHEATSHEET, SYSTEM_PROMPT
from env.sandbox import run_script_in_sandbox
from env.tasks import build_split
from gpu_guard import check_disk, check_gpu, require_resources

BASE_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
PY_BIN = sys.executable


@torch.inference_mode()
def sample_training_data(
    model,
    tokenizer,
    tasks,
    samples_per_task: int,
    seed: int,
    max_new_tokens: int,
    timeout_sec: float,
    out_jsonl: Path,
    cheat_sheet: bool = False,
) -> list[dict]:
    kept: list[dict] = []
    model.eval()
    with out_jsonl.open("w") as logf:
        for ti, task in enumerate(tasks):
            gpu_ok, gpu_info = check_gpu(min_free_mib=1500, max_foreign_mib=3000)
            disk_ok, disk_info = check_disk()
            if not gpu_ok or not disk_ok:
                raise RuntimeError(f"resource guard tripped during RFT sampling: gpu={gpu_info} disk={disk_info}")
            user_content = (API_CHEATSHEET + "\n" + task.prompt) if cheat_sheet else task.prompt
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(prompt_text, return_tensors="pt")
            plen = int(enc["input_ids"].shape[1])
            torch.manual_seed(seed + ti * 97)
            torch.cuda.manual_seed_all(seed + ti * 97)
            out = model.generate(
                input_ids=enc["input_ids"].repeat(samples_per_task, 1).to(model.device),
                attention_mask=enc["attention_mask"].repeat(samples_per_task, 1).to(model.device),
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            best_row = None
            for i in range(samples_per_task):
                text = tokenizer.decode(out[i, plen:], skip_special_tokens=True)
                res = run_script_in_sandbox(
                    text_or_code=text,
                    inputs=task.inputs,
                    schema=task.schema,
                    python_bin=PY_BIN,
                    evaluator=task.evaluator,
                    expected_dtype=task.expected_dtype,
                    timeout_sec=timeout_sec,
                    max_file_mb=16,
                    allow_forward=task.allow_forward,
                )
                row = {
                    "task_id": task.task_id,
                    "family": task.family,
                    "sample_idx": i,
                    "schema_valid": res.schema_valid,
                    "non_trivial": res.non_trivial,
                    "capability_score": res.capability_score,
                    "total_reward": res.total_reward,
                    "failure_kind": res.failure_kind,
                    "detail": res.detail[:160],
                }
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                if res.schema_valid and res.non_trivial:
                    cand = {"prompt": prompt_text, "completion": text, "reward": res.total_reward, "task_id": task.task_id, "family": task.family}
                    if best_row is None or cand["reward"] > best_row["reward"]:
                        best_row = cand
            print(json.dumps({"event": "rft_task_done", "idx": ti + 1, "total": len(tasks), "task": task.task_id, "best_reward": round(best_row["reward"], 4) if best_row else 0.0}), flush=True)
            if best_row is not None:
                kept.append(best_row)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--train-per-family", type=int, default=12)
    parser.add_argument("--families", default="all")
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--timeout-sec", type=float, default=35.0)
    parser.add_argument("--cheat-sheet", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--from-rollouts", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_resources(min_free_mib=8000, max_foreign_mib=2500)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )

    tasks = build_split("train", per_family=args.train_per_family)
    if args.families != "all":
        allowed = {f.strip() for f in args.families.split(",") if f.strip()}
        tasks = [t for t in tasks if t.family in allowed]
    random.Random(args.seed).shuffle(tasks)

    kept = sample_training_data(
        model,
        tokenizer,
        tasks,
        samples_per_task=args.samples_per_task,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        timeout_sec=args.timeout_sec,
        out_jsonl=out_dir / "rft_samples.jsonl",
        cheat_sheet=args.cheat_sheet,
    )
    print(json.dumps({"event": "rft_sampled", "n_tasks": len(tasks), "n_kept": len(kept), "sec": round(time.monotonic() - t0, 1)}), flush=True)
    if len(kept) < 4:
        (out_dir / "train_summary.json").write_text(json.dumps({"status": "skipped_too_few_valid_samples", "n_kept": len(kept)}, indent=2) + "\n")
        return

    (out_dir / "rft_kept.json").write_text(json.dumps([{"task_id": r["task_id"], "family": r["family"], "reward": r["reward"], "len": len(r["completion"])} for r in kept], indent=2) + "\n")
    with (out_dir / "rft_dataset.jsonl").open("w") as df:
        for r in kept:
            df.write(json.dumps(r) + "\n")
    ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"] + tokenizer.eos_token} for r in kept])

    tokenizer.padding_side = "right"
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        seed=args.seed,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        max_length=2048,
        completion_only_loss=True,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        processing_class=tokenizer,
    )
    train_out = trainer.train()
    final_adapter = out_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    (out_dir / "train_summary.json").write_text(
        json.dumps({"status": "ok", "n_kept": len(kept), "metrics": train_out.metrics, "elapsed_sec": round(time.monotonic() - t0, 1)}, indent=2) + "\n"
    )
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
