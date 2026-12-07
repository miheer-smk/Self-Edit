import os
import sys
import gc
import re
import json
import time
import math
import hashlib
import statistics
from pathlib import Path
from datetime import datetime, timezone

root = Path(os.environ["STAGE20_ROOT"])
runtime = Path(os.environ["STAGE20_RUNTIME"])
run = Path(os.environ["STAGE20_RUN"])

sys.path.insert(0, str(runtime))

import torch
import transformers

from transformers import (
    AutoTokenizer,
    AutoModelForImageTextToText,
    GenerationConfig,
)

MAX_NEW_TOKENS = 2048

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def utc_now():
    return datetime.now(timezone.utc).isoformat()

manifest_path = root / "evidence" / "checkpoint_manifest.json"
manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

models = {
    item["role"]: item
    for item in manifest["models"]
}

# Fixed evaluation questions.
# No questions or settings are selected using model outcomes.

questions = [
    {
        "id": "Q01",
        "category": "arithmetic",
        "question": "Calculate 18 multiplied by 7, then subtract 23.",
        "answer": 103,
    },
    {
        "id": "Q02",
        "category": "arithmetic",
        "question": "Divide 84 by 7 and add 19.",
        "answer": 31,
    },
    {
        "id": "Q03",
        "category": "word_problem",
        "question": (
            "A shop receives 3 boxes containing 24 notebooks "
            "each. It sells 17 notebooks. How many remain?"
        ),
        "answer": 55,
    },
    {
        "id": "Q04",
        "category": "word_problem",
        "question": (
            "Five buses carry 16 passengers each. "
            "At a station, 29 passengers get off. "
            "How many passengers remain?"
        ),
        "answer": 51,
    },
    {
        "id": "Q05",
        "category": "arithmetic",
        "question": "Calculate 144 divided by 12, plus 27.",
        "answer": 39,
    },
    {
        "id": "Q06",
        "category": "word_problem",
        "question": (
            "A warehouse has 120 units. Four customers "
            "each purchase 18 units. How many remain?"
        ),
        "answer": 48,
    },
    {
        "id": "Q07",
        "category": "word_problem",
        "question": (
            "A student reads 35 pages per day for three "
            "days. Of those pages, 26 were revision pages. "
            "How many were not revision pages?"
        ),
        "answer": 79,
    },
    {
        "id": "Q08",
        "category": "percentage",
        "question": "What is 15 percent of 240?",
        "answer": 36,
    },
    {
        "id": "Q09",
        "category": "algebra",
        "question": "Solve for the integer x: 7x + 9 = 65.",
        "answer": 8,
    },
    {
        "id": "Q10",
        "category": "unit_reasoning",
        "question": (
            "How many minutes are there in "
            "3 hours and 25 minutes?"
        ),
        "answer": 205,
    },
    {
        "id": "Q11",
        "category": "word_problem",
        "question": (
            "There are 8 tables with 7 chairs each and "
            "5 tables with 4 chairs each. "
            "How many chairs are there altogether?"
        ),
        "answer": 76,
    },
    {
        "id": "Q12",
        "category": "word_problem",
        "question": (
            "A customer buys 4 items costing 17 rupees "
            "each and 3 items costing 9 rupees each. "
            "What is the total cost in rupees?"
        ),
        "answer": 95,
    },
]

instruction = (
    "\nSolve the problem. After your reasoning, "
    "write the final answer on its own line "
    "using exactly this format: FINAL: integer"
)

plan = {
    "stage": "20A.3",
    "created_utc": utc_now(),
    "scope": "Independent fixed-checkpoint exploratory evaluation",
    "questions": questions,
    "instruction": instruction,
    "model_order": ["original", "edited"],
    "thinking_enabled": True,
    "do_sample": False,
    "max_new_tokens": MAX_NEW_TOKENS,
    "dtype": "bfloat16",
    "attention_implementation": "eager",
    "primary_metrics": [
        "thinking_closed",
        "strict_correctness",
    ],
    "secondary_metrics": [
        "format_valid",
        "eos_reached",
        "budget_exhausted",
        "generated_tokens",
    ],
    "scoring": (
        "Correctness requires a FINAL: integer line "
        "after the generated closing thinking marker. "
        "Missing or conflicting final answers are not correct."
    ),
    "manifest_sha256": sha256(manifest_path),
}

plan_path = run / "evaluation_plan.json"
write_json(plan_path, plan)

print("\n===== FIXED EVALUATION PLAN =====")
print("Questions:", len(questions))
print("Generations:", 2 * len(questions))
print("Maximum new tokens:", MAX_NEW_TOKENS)
print("Decoding: greedy")
print("Plan SHA256:", sha256(plan_path))

if transformers.__version__ != "5.5.0":
    raise RuntimeError("Unexpected Transformers version.")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable.")

if not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 unavailable.")

free, total = torch.cuda.mem_get_info()

print("Free VRAM:", round(free / 1024**3, 3), "GiB")

if free < 5 * 1024**3:
    raise RuntimeError("Insufficient free VRAM.")

def check_files(record):
    directory = Path(record["local_directory"])

    for item in record["files"]:
        path = directory / item["name"]

        if not path.is_file():
            raise RuntimeError(f"Missing file: {path}")

        if path.stat().st_size != item["size_bytes"]:
            raise RuntimeError(f"File size mismatch: {path}")

        if sha256(path) != item["sha256"]:
            raise RuntimeError(f"Checkpoint hash mismatch: {path}")

print("\n===== PRE-EXPERIMENT INTEGRITY =====")

for role, record in models.items():
    check_files(record)
    print(f"[PASS] {role}: checkpoint files unchanged.")

def score_output(text, expected, token_count, eos_reached):

    closed = "</think>" in text

    if closed:
        final_text = text.split("</think>", 1)[1]
    else:
        final_text = ""

    final_text = re.sub(
        r"<\|(?:im_end|endoftext)\|>",
        "",
        final_text,
    ).strip()

    matches = re.findall(
        r"(?m)^\s*FINAL:\s*(-?\d+)\s*$",
        final_text,
    )

    # Strict output contract: a single answer marker,
    # appearing as the final nonempty line.

    lines = [
        line.strip()
        for line in final_text.splitlines()
        if line.strip()
    ]

    valid = (
        closed
        and len(matches) == 1
        and bool(lines)
        and re.fullmatch(
            r"FINAL:\s*-?\d+",
            lines[-1],
        ) is not None
    )

    parsed = int(matches[0]) if valid else None

    return {
        "thinking_closed": closed,
        "format_valid": valid,
        "parsed_answer": parsed,
        "expected_answer": expected,
        "correct": bool(valid and parsed == expected),
        "eos_reached": eos_reached,
        "budget_exhausted": (
            token_count == MAX_NEW_TOKENS
            and not eos_reached
        ),
    }

all_results = {}
reference_inputs = {}

for role in ("original", "edited"):

    print(f"\n========== EVALUATING {role.upper()} ==========")

    record = models[role]
    directory = Path(record["local_directory"])

    tokenizer = AutoTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        trust_remote_code=False,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, info = (
        AutoModelForImageTextToText.from_pretrained(
            str(directory),
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
        )
    )

    if any(
        info.get(key)
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
    ):
        raise RuntimeError(
            f"Unexpected loading diagnostics: {info}"
        )

    model.eval()

    eos_ids = set()

    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)

        if (
            isinstance(token_id, int)
            and tokenizer.convert_ids_to_tokens(token_id) == token
        ):
            eos_ids.add(token_id)

    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    if not eos_ids:
        raise RuntimeError("No verified EOS token.")

    pad_id = tokenizer.pad_token_id

    if pad_id is None:
        pad_id = min(eos_ids)

    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        eos_token_id=sorted(eos_ids),
        pad_token_id=pad_id,
    )

    results = []

    for index, question in enumerate(questions, 1):

        messages = [
            {
                "role": "user",
                "content": question["question"] + instruction,
            }
        ]

        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

        if not rendered.rstrip().endswith("<think>"):
            raise RuntimeError(
                "Thinking mode was not correctly enabled."
            )

        inputs = tokenizer(
            rendered,
            add_special_tokens=False,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"][0].tolist()

        if role == "original":
            reference_inputs[question["id"]] = input_ids

        elif input_ids != reference_inputs[question["id"]]:
            raise RuntimeError("Paired input tokens differ.")

        inputs = {
            key: value.to("cuda:0")
            for key, value in inputs.items()
        }

        input_length = inputs["input_ids"].shape[-1]

        print(
            f"\n[{role} {index}/{len(questions)}] "
            f"{question['id']} started",
            flush=True,
        )

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                generation_config=generation_config,
            )

        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        token_ids = (
            generated[0, input_length:]
            .detach()
            .cpu()
            .tolist()
        )

        text = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        eos_reached = bool(
            token_ids and token_ids[-1] in eos_ids
        )

        scoring = score_output(
            text,
            question["answer"],
            len(token_ids),
            eos_reached,
        )

        row = {
            "role": role,
            "revision": record["revision"],
            "question_id": question["id"],
            "category": question["category"],
            "input_token_ids": input_ids,
            "generated_token_ids": token_ids,
            "generated_text": text,
            "generated_tokens": len(token_ids),
            "generation_seconds": seconds,
            **scoring,
        }

        write_json(
            run / role / f"{question['id']}.json",
            row,
        )

        results.append(row)

        print(
            f"  Thinking closed: {row['thinking_closed']}\n"
            f"  Format valid:    {row['format_valid']}\n"
            f"  Correct:         {row['correct']}\n"
            f"  Tokens:          {len(token_ids)}\n"
            f"  Budget exhausted:{row['budget_exhausted']}\n"
            f"  Seconds:         {seconds:.2f}",
            flush=True,
        )

        del generated, inputs

    all_results[role] = results

    peak = torch.cuda.max_memory_allocated()

    print(
        f"\n{role.upper()} peak allocated VRAM: "
        f"{peak / 1024**3:.3f} GiB"
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

def summarize(rows):

    n = len(rows)

    return {
        "questions": n,
        "thinking_completed": sum(
            row["thinking_closed"] for row in rows
        ),
        "format_valid": sum(
            row["format_valid"] for row in rows
        ),
        "correct": sum(
            row["correct"] for row in rows
        ),
        "eos_reached": sum(
            row["eos_reached"] for row in rows
        ),
        "budget_exhausted": sum(
            row["budget_exhausted"] for row in rows
        ),
        "mean_generated_tokens": statistics.mean(
            row["generated_tokens"] for row in rows
        ),
        "median_generated_tokens": statistics.median(
            row["generated_tokens"] for row in rows
        ),
        "total_generation_seconds": sum(
            row["generation_seconds"] for row in rows
        ),
    }

original_summary = summarize(all_results["original"])
edited_summary = summarize(all_results["edited"])

pairs = []

for a, b in zip(
    all_results["original"],
    all_results["edited"],
    strict=True,
):

    if a["question_id"] != b["question_id"]:
        raise RuntimeError("Question pairing mismatch.")

    pairs.append({
        "question_id": a["question_id"],
        "original_correct": a["correct"],
        "edited_correct": b["correct"],
        "original_thinking_closed": a["thinking_closed"],
        "edited_thinking_closed": b["thinking_closed"],
        "original_tokens": a["generated_tokens"],
        "edited_tokens": b["generated_tokens"],
    })

gains = sum(
    not row["original_correct"]
    and row["edited_correct"]
    for row in pairs
)

regressions = sum(
    row["original_correct"]
    and not row["edited_correct"]
    for row in pairs
)

completion_gains = sum(
    not row["original_thinking_closed"]
    and row["edited_thinking_closed"]
    for row in pairs
)

completion_regressions = sum(
    row["original_thinking_closed"]
    and not row["edited_thinking_closed"]
    for row in pairs
)

def exact_mcnemar(gain, loss):

    n = gain + loss

    if n == 0:
        return 1.0

    return min(
        1.0,
        2 * sum(
            math.comb(n, k)
            for k in range(min(gain, loss) + 1)
        ) / (2 ** n),
    )

print("\n===== POST-EXPERIMENT INTEGRITY =====")

for role, record in models.items():
    check_files(record)
    print(f"[PASS] {role}: checkpoint files unchanged.")

report = {
    "stage": "20A.3",
    "status": "EVALUATION_COMPLETE",
    "completed_utc": utc_now(),
    "evaluation_plan_sha256": sha256(plan_path),
    "source_sha256": sha256(Path(__file__)),
    "manifest_sha256": sha256(manifest_path),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "original": original_summary,
    "edited": edited_summary,
    "paired_correctness_gains": gains,
    "paired_correctness_regressions": regressions,
    "paired_completion_gains": completion_gains,
    "paired_completion_regressions": completion_regressions,
    "correctness_delta_percentage_points": (
        100 * (gains - regressions) / len(questions)
    ),
    "completion_delta_percentage_points": (
        100 * (
            completion_gains - completion_regressions
        ) / len(questions)
    ),
    "correctness_exact_mcnemar_p": exact_mcnemar(
        gains, regressions
    ),
    "completion_exact_mcnemar_p": exact_mcnemar(
        completion_gains, completion_regressions
    ),
    "paired_results": pairs,
    "generation_calls": 24,
    "training_steps": 0,
    "parameter_modifications": 0,
    "checkpoint_files_unchanged": True,
    "confirmatory_evaluation": False,
    "global_capability_preservation_established": False,
    "self_repair_established": False,
    "rsi_established": False,
}

report_path = run / "summary.json"

write_json(report_path, report)

print("\n========== FINAL COMPARISON ==========")

for metric in (
    "thinking_completed",
    "format_valid",
    "correct",
    "eos_reached",
    "budget_exhausted",
    "mean_generated_tokens",
    "median_generated_tokens",
):
    print(
        f"{metric:26s} | "
        f"original={original_summary[metric]:8.2f} | "
        f"edited={edited_summary[metric]:8.2f}"
    )

print("\nCorrectness gains:", gains)
print("Correctness regressions:", regressions)
print("Thinking completion gains:", completion_gains)
print("Thinking completion regressions:", completion_regressions)
print(
    "Accuracy delta (percentage points):",
    report["correctness_delta_percentage_points"],
)
print(
    "Completion delta (percentage points):",
    report["completion_delta_percentage_points"],
)
print(
    "Correctness exact McNemar p:",
    report["correctness_exact_mcnemar_p"],
)

print("\nGeneration calls: 24")
print("Training steps: 0")
print("Parameter modifications: 0")
print("Report:", report_path)
print("Report SHA256:", sha256(report_path))
print("\nSTAGE 20A.3 EVALUATION COMPLETE")