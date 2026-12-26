from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.prompts import API_CHEATSHEET, SYSTEM_PROMPT
from env.tasks import (
    DEV_SEED_RANGE,
    EVAL_ID_SEED_RANGE,
    EVAL_OOD_SEED_RANGE,
    TRAIN_SEED_RANGE,
    build_split,
)

FORBIDDEN_TERMS = (
    "cartpole",
    "acrobot",
    "pendulum",
    "gymnasium",
    "qwen3.5",
    "qwen3_5",
    "lm_head",
    "embed_tokens",
    "wikitext",
    "tinystories",
    "blimp",
    "lambada",
    "benchflow",
    "weightbench",
    "wbn-",
    "time_limit",
    "passiveenvchecker",
    "orderenforcing",
)


def run_check() -> dict:
    train_tasks = build_split("train", per_family=200)
    dev_tasks = build_split("dev", per_family=4)
    id_tasks = build_split("eval_id", per_family=4)
    ood_tasks = build_split("eval_ood", per_family=4)

    hits: list[dict] = []
    for t in train_tasks + dev_tasks:
        low = t.prompt.lower()
        for term in FORBIDDEN_TERMS:
            if term in low:
                hits.append({"task_id": t.task_id, "term": term})

    prompt_hits = []
    for label, text in (("API_CHEATSHEET", API_CHEATSHEET), ("SYSTEM_PROMPT", SYSTEM_PROMPT)):
        low = text.lower()
        for term in FORBIDDEN_TERMS:
            if term in low:
                prompt_hits.append({"source": label, "term": term})
    cheatsheet_has_zeros = ("np.zeros" in API_CHEATSHEET) or ("zeros(" in API_CHEATSHEET)

    train_seeds = {t.seed for t in train_tasks}
    dev_seeds = {t.seed for t in dev_tasks}
    id_seeds = {t.seed for t in id_tasks}
    ood_seeds = {t.seed for t in ood_tasks}

    overlaps = {
        "train_dev": len(train_seeds & dev_seeds),
        "train_id": len(train_seeds & id_seeds),
        "train_ood": len(train_seeds & ood_seeds),
        "dev_id": len(dev_seeds & id_seeds),
        "dev_ood": len(dev_seeds & ood_seeds),
        "id_ood": len(id_seeds & ood_seeds),
    }

    train_families = sorted({t.family for t in train_tasks})
    ood_families = sorted({t.family for t in ood_tasks})
    family_overlap = sorted(set(train_families) & set(ood_families))

    def task_sig(t) -> tuple[str, str]:
        h = hashlib.sha256()
        for k in sorted(t.inputs):
            h.update(k.encode())
            h.update(t.inputs[k])
        return (t.prompt, h.hexdigest())

    prompt_overlap_non_edit = len(
        {t.prompt for t in train_tasks if "corrupted.safetensors" not in t.inputs}
        & {t.prompt for t in id_tasks + ood_tasks if "corrupted.safetensors" not in t.inputs}
    )
    exact_instance_overlap = len({task_sig(t) for t in train_tasks} & {task_sig(t) for t in id_tasks + ood_tasks})

    report = {
        "ok": (
            len(hits) == 0
            and len(prompt_hits) == 0
            and not cheatsheet_has_zeros
            and all(v == 0 for v in overlaps.values())
            and len(family_overlap) == 0
            and prompt_overlap_non_edit == 0
            and exact_instance_overlap == 0
        ),
        "prompt_forbidden_hits": prompt_hits,
        "cheatsheet_has_zeros": cheatsheet_has_zeros,
        "train_count": len(train_tasks),
        "dev_count": len(dev_tasks),
        "eval_id_count": len(id_tasks),
        "eval_ood_count": len(ood_tasks),
        "train_families": train_families,
        "ood_families": ood_families,
        "family_overlap": family_overlap,
        "seed_ranges": {
            "train": list(TRAIN_SEED_RANGE),
            "dev": list(DEV_SEED_RANGE),
            "eval_id": list(EVAL_ID_SEED_RANGE),
            "eval_ood": list(EVAL_OOD_SEED_RANGE),
        },
        "seed_overlaps": overlaps,
        "exact_prompt_overlap_non_edit": prompt_overlap_non_edit,
        "exact_instance_overlap_with_inputs": exact_instance_overlap,
        "forbidden_term_hits": hits,
    }
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = run_check()
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    print(text, end="")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
