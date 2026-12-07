import os
import sys
import gc
import re
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone

root = Path(os.environ["STAGE20_ROOT"])
run = Path(os.environ["STAGE20_RUN"])
previous = Path(os.environ["STAGE20_PREVIOUS"])

sys.path.insert(0, os.environ["STAGE20_RUNTIME"])

import torch
import transformers

from transformers import (
    AutoTokenizer,
    AutoModelForImageTextToText,
    GenerationConfig,
)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

manifest_path = root / "evidence" / "checkpoint_manifest.json"

assert sha256(manifest_path) == (
    "509846ee7c361d7f73778f00b48a91e57"
    "b9c902e57590e8bf55eb50184c22e3f"
)

assert sha256(previous / "evaluation_plan.json") == (
    "a459558607b80d267b4cdb45278da20b3e"
    "bf236b9dedfde8e4622169e17ca839"
)

manifest = read(manifest_path)

models = {
    m["role"]: m
    for m in manifest["models"]
}

old_plan = read(previous / "evaluation_plan.json")

questions = [
    dict(q, suite="previous_arithmetic")
    for q in old_plan["questions"]
]

additional = [
    ("R01", "knowledge", "How many days are in a week?", 7),
    ("R02", "knowledge", "How many months are in a year?", 12),
    ("R03", "knowledge", "How many sides does a hexagon have?", 6),
    ("R04", "knowledge", "How many degrees are in a right angle?", 90),
    ("R05", "logic", "Which is larger: 19 or 23?", 23),
    ("R06", "logic", "What is the next integer in the sequence 2, 4, 6, 8?", 10),
    ("R07", "logic", "If today is Monday, how many days until Thursday?", 3),
    ("R08", "logic", "How many distinct integers are in the list 2, 2, 3, 5, 5?", 3),
    ("R09", "computation", "What is the remainder when 29 is divided by 5?", 4),
    ("R10", "computation", "What is two raised to the fifth power?", 32),
    ("R11", "text_counting", "How many letters are in the English word apple?", 5),
    ("R12", "text_counting", "How many times does A appear in BANANA?", 3),
]

questions.extend(
    {
        "id": qid,
        "category": category,
        "question": question,
        "answer": answer,
        "suite": "additional_control",
    }
    for qid, category, question, answer in additional
)

instruction = (
    "\nAnswer with exactly one line in this format: "
    "FINAL: integer"
)

budget = 128

plan = {
    "stage": "20A.4",
    "questions": questions,
    "instruction": instruction,
    "thinking_enabled": False,
    "do_sample": False,
    "max_new_tokens": budget,
    "dtype": "bfloat16",
    "scope": "Fixed-checkpoint non-thinking control",
    "confirmatory": False,
    "model_order": ["original", "edited"],
}

save(run / "evaluation_plan.json", plan)

print("========== STAGE 20A.4 ==========")
print("Questions per checkpoint:", len(questions))
print("Total generations:", 2 * len(questions))
print("Thinking mode: disabled")
print("Token budget:", budget)
print("Plan SHA256:", sha256(run / "evaluation_plan.json"))

assert transformers.__version__ == "5.5.0"
assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()

free, total = torch.cuda.mem_get_info()

print("Free VRAM GiB:", round(free / 1024**3, 3))

if free < 5 * 1024**3:
    raise RuntimeError("Insufficient free VRAM.")

def check_files(record):
    directory = Path(record["local_directory"])

    for f in record["files"]:
        p = directory / f["name"]

        if sha256(p) != f["sha256"]:
            raise RuntimeError(f"Checkpoint mismatch: {p}")

for record in models.values():
    check_files(record)

results = {}
reference_inputs = {}

for role in ("original", "edited"):

    print(f"\n===== {role.upper()} =====")

    record = models[role]
    directory = record["local_directory"]

    tokenizer = AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
    )

    model, info = (
        AutoModelForImageTextToText.from_pretrained(
            directory,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
        )
    )

    if any(info.get(k) for k in (
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs",
    )):
        raise RuntimeError(str(info))

    model.eval()

    eos = set()

    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)

        if (
            isinstance(tid, int)
            and tokenizer.convert_ids_to_tokens(tid) == token
        ):
            eos.add(tid)

    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    if not eos:
        raise RuntimeError("No EOS token.")

    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=budget,
        use_cache=True,
        eos_token_id=sorted(eos),
        pad_token_id=(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else min(eos)
        ),
    )

    records = []

    for q in questions:

        messages = [{
            "role": "user",
            "content": q["question"] + instruction,
        }]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        assistant_prefix = prompt.rsplit(
            "<|im_start|>assistant", 1
        )[-1]

        if (
            "<think>" in assistant_prefix
            and "</think>" not in assistant_prefix
        ):
            raise RuntimeError(
                "Unexpected open thinking block."
            )

        inputs = tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"][0].tolist()

        if role == "original":
            reference_inputs[q["id"]] = input_ids
        else:
            assert input_ids == reference_inputs[q["id"]]

        inputs = {
            k: v.to("cuda:0")
            for k, v in inputs.items()
        }

        length = inputs["input_ids"].shape[-1]

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                generation_config=config,
            )

        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        ids = output[0, length:].cpu().tolist()

        text = tokenizer.decode(
            ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        closed_normally = bool(ids and ids[-1] in eos)

        clean = re.sub(
            r"<\|(?:im_end|endoftext)\|>",
            "",
            text,
        ).strip()

        match = re.fullmatch(
            r"FINAL:\s*(-?\d+)",
            clean,
        )

        answer = int(match.group(1)) if match else None

        row = {
            "role": role,
            "question_id": q["id"],
            "suite": q["suite"],
            "category": q["category"],
            "input_token_ids": input_ids,
            "generated_token_ids": ids,
            "generated_text": text,
            "expected_answer": q["answer"],
            "parsed_answer": answer,
            "format_valid": bool(match),
            "correct": answer == q["answer"],
            "eos_reached": closed_normally,
            "budget_exhausted": (
                len(ids) == budget
                and not closed_normally
            ),
            "generated_tokens": len(ids),
            "seconds": seconds,
        }

        records.append(row)

        save(run / role / f'{q["id"]}.json', row)

        print(
            f'{q["id"]}: '
            f'correct={row["correct"]} | '
            f'answer={answer} | '
            f'tokens={len(ids)} | '
            f'{seconds:.2f}s',
            flush=True,
        )

        del inputs, output

    results[role] = records

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

def summarize(rows):
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "format_valid": sum(r["format_valid"] for r in rows),
        "eos_reached": sum(r["eos_reached"] for r in rows),
        "budget_exhausted": sum(r["budget_exhausted"] for r in rows),
        "mean_tokens": sum(
            r["generated_tokens"] for r in rows
        ) / len(rows),
    }

pairs = []

for a, b in zip(
    results["original"],
    results["edited"],
    strict=True,
):
    assert a["question_id"] == b["question_id"]

    pairs.append({
        "question_id": a["question_id"],
        "suite": a["suite"],
        "original_correct": a["correct"],
        "edited_correct": b["correct"],
    })

gains = sum(
    not p["original_correct"] and p["edited_correct"]
    for p in pairs
)

losses = sum(
    p["original_correct"] and not p["edited_correct"]
    for p in pairs
)

for record in models.values():
    check_files(record)

report = {
    "stage": "20A.4",
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "original": summarize(results["original"]),
    "edited": summarize(results["edited"]),
    "suites": {
        suite: {
            role: summarize([
                r for r in results[role]
                if r["suite"] == suite
            ])
            for role in ("original", "edited")
        }
        for suite in (
            "previous_arithmetic",
            "additional_control",
        )
    },
    "gains": gains,
    "regressions": losses,
    "pairs": pairs,
    "generation_calls": 48,
    "parameter_modifications": 0,
    "training_steps": 0,
    "checkpoint_files_unchanged": True,
    "confirmatory_evaluation": False,
    "source_sha256": sha256(Path(__file__)),
    "plan_sha256": sha256(run / "evaluation_plan.json"),
}

save(run / "summary.json", report)

print("\n===== FINAL COMPARISON =====")

print(json.dumps({
    "original": report["original"],
    "edited": report["edited"],
    "suites": report["suites"],
    "gains": gains,
    "regressions": losses,
}, indent=2))

print("\nCheckpoint integrity: PASS")
print("Generation calls: 48")
print("Parameter modifications: 0")
print("Report SHA256:", sha256(run / "summary.json"))
print("STAGE 20A.4 COMPLETE")