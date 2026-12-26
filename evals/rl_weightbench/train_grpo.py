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
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.prompts import API_CHEATSHEET, SYSTEM_PROMPT
from env.sandbox import run_script_in_sandbox
from env.tasks import TaskSpec, build_split
from gpu_guard import check_disk, check_gpu, require_resources

BASE_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
PY_BIN = sys.executable


class ResourceGuardCallback(TrainerCallback):
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.tripped_reason: str | None = None

    def on_step_end(self, args, state, control, **kwargs):
        disk_ok, disk_info = check_disk()
        gpu_ok, gpu_info = check_gpu(min_free_mib=1500, max_foreign_mib=3000)
        if not disk_ok or not gpu_ok:
            self.tripped_reason = json.dumps({"step": state.global_step, "disk": disk_info, "gpu": gpu_info})
            (self.out_dir / "guard_trip.json").write_text(self.tripped_reason + "\n")
            print(f"RESOURCE_GUARD_TRIP: {self.tripped_reason}", flush=True)
            control.should_save = True
            control.should_training_stop = True
        return control


def _completion_to_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def make_reward_fn(task_by_id: dict[str, TaskSpec], rollout_log: Path, timeout_sec: float):
    state = {"call": 0}

    def reward_fn(prompts, completions, task_id, **kwargs) -> list[float]:
        state["call"] += 1
        rewards: list[float] = []
        with rollout_log.open("a") as logf:
            for tid, comp in zip(task_id, completions):
                task = task_by_id[tid]
                text = _completion_to_text(comp)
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
                rewards.append(float(res.total_reward))
                row = {
                    "call": state["call"],
                    "task_id": tid,
                    "family": task.family,
                    "subtype": task.subtype,
                    "audit_ok": res.audit_ok,
                    "schema_valid": res.schema_valid,
                    "non_trivial": res.non_trivial,
                    "capability_score": round(res.capability_score, 6),
                    "total_reward": round(res.total_reward, 6),
                    "failure_kind": res.failure_kind,
                    "detail": res.detail[:200],
                    "out_chars": len(text),
                    "text_head": text[:200],
                    "text_tail": text[-200:],
                    "elapsed_sec": round(res.elapsed_sec, 3),
                }
                logf.write(json.dumps(row) + "\n")
        mean_r = sum(rewards) / len(rewards) if rewards else 0.0
        n_valid = sum(1 for r in rewards if r >= 0.10)
        print(
            json.dumps(
                {
                    "event": "reward_batch",
                    "call": state["call"],
                    "n": len(rewards),
                    "valid": n_valid,
                    "mean_reward": round(mean_r, 4),
                    "rewards": [round(r, 3) for r in rewards],
                }
            ),
            flush=True,
        )
        return rewards

    return reward_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--train-per-family", type=int, default=40)
    parser.add_argument("--families", default="all")
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--save-steps", type=int, default=8)
    parser.add_argument("--timeout-sec", type=float, default=35.0)
    parser.add_argument("--cheat-sheet", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--beta", type=float, default=0.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_info = require_resources(min_free_mib=8000, max_foreign_mib=2500)
    print(json.dumps({"event": "preflight", "args": vars(args), "resources": res_info}), flush=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    t0 = time.monotonic()
    tasks = build_split("train", per_family=args.train_per_family)
    if args.families != "all":
        allowed = {f.strip() for f in args.families.split(",") if f.strip()}
        tasks = [t for t in tasks if t.family in allowed]
    import random
    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    task_by_id = {t.task_id: t for t in tasks}

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    rows = []
    for t in tasks:
        user_content = (API_CHEATSHEET + "\n" + t.prompt) if args.cheat_sheet else t.prompt
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        rows.append({"prompt": prompt_text, "task_id": t.task_id, "family": t.family})
    train_ds = Dataset.from_list(rows)

    print(json.dumps({"event": "dataset_ready", "n_tasks": len(train_ds), "build_sec": round(time.monotonic() - t0, 2)}), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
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
    model.print_trainable_parameters()

    rollout_log = out_dir / "rollouts.jsonl"
    guard = ResourceGuardCallback(out_dir)

    grpo_args = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        seed=args.seed,
        data_seed=args.seed,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        loss_type="dapo",
        scale_rewards="group",
        mask_truncated_completions=True,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        generation_kwargs={"use_cache": True},
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_reward_fn(task_by_id, rollout_log, args.timeout_sec),
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=[guard],
    )

    t_train = time.monotonic()
    resume_arg = args.resume and any((out_dir / "checkpoints").glob("checkpoint-*"))
    train_out = trainer.train(resume_from_checkpoint=resume_arg or None)
    train_sec = round(time.monotonic() - t_train, 2)

    final_adapter = out_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "global_step": trainer.state.global_step,
                "train_sec": train_sec,
                "metrics": train_out.metrics,
                "guard_tripped": guard.tripped_reason,
                "log_history": trainer.state.log_history,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "event": "train_done",
                "step": trainer.state.global_step,
                "train_sec": train_sec,
                "guard_tripped": guard.tripped_reason is not None,
            }
        ),
        flush=True,
    )

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if guard.tripped_reason is not None:
        raise SystemExit(42)


if __name__ == "__main__":
    main()
