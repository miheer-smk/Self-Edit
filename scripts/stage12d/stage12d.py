import sys
import json
import random
import time
import shutil
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(sys.argv[1])
RUN = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))

import stage7a as a
import stage10a as b

require = a.require
DEV = a.DEV
OUT = RUN / "evidence"

def cases():
    triples = [
        ("box", "red", "blue"),
        ("flag", "green", "yellow"),
        ("card", "white", "black"),
        ("cup", "orange", "purple"),
        ("key", "silver", "gold"),
        ("bag", "brown", "pink"),
        ("tile", "black", "white"),
        ("folder", "blue", "red"),
        ("lamp", "yellow", "green"),
        ("plate", "purple", "orange"),
        ("pen", "pink", "brown"),
        ("door", "gold", "silver")
    ]

    out = []

    for i, (obj, c, d) in enumerate(triples):

        qs = [
            f"Is the {obj} {c}?",
            f"Is the {obj} {d}?"
        ]

        ans = ["TRUE", "FALSE"]

        if i % 2:
            qs.reverse()
            ans.reverse()

        out.append({
            "paragraph":
                f"The {obj} is exactly one color: {c}.",
            "questions": qs,
            "answers": ans
        })

    return out


def summarize(records):

    require(
        set(records) == {
            (g,v,l)
            for g in range(12)
            for v in range(2)
            for l in range(2)
        },
        "Incomplete record coverage"
    )

    shifts = []
    group_effects = []

    transitions = {
        "no_to_yes": 0,
        "yes_to_no": 0,
        "unchanged": 0,
        "tie_in_either": 0
    }

    for g in range(12):

        ds = []

        for v in range(2):

            x = records[g,v,0]
            y = records[g,v,1]

            require(
                x["target"] == y["target"],
                "Target mismatch"
            )

            d = (
                y["yes_minus_no"]
                - x["yes_minus_no"]
            )

            shifts.append(d)
            ds.append(d)

            p, q = x["selected"], y["selected"]

            if p is None or q is None:
                k = "tie_in_either"
            elif p == q:
                k = "unchanged"
            elif p == "FALSE":
                k = "no_to_yes"
            else:
                k = "yes_to_no"

            transitions[k] += 1

        group_effects.append(mean(ds))

    positive = sum(d > 0 for d in group_effects)

    return {
        "views": len(records),
        "correct": sum(
            r["selected"] == r["target"]
            for r in records.values()
        ),
        "layout0_correct": sum(
            r["selected"] == r["target"]
            for k,r in records.items()
            if k[2] == 0
        ),
        "layout1_correct": sum(
            r["selected"] == r["target"]
            for k,r in records.items()
            if k[2] == 1
        ),
        "positive_question_shifts":
            sum(d > 0 for d in shifts),
        "negative_question_shifts":
            sum(d < 0 for d in shifts),
        "zero_question_shifts":
            sum(d == 0 for d in shifts),
        "mean_question_shift": mean(shifts),
        "positive_group_means": positive,
        "group_mean_shifts": group_effects,
        "transitions": transitions,
        "descriptive_screen_met": positive >= 10
    }


def selftest():

    cs = cases()

    require(len(cs) == 12, "Case count")

    require(
        all(
            sorted(c["answers"]) == ["FALSE","TRUE"]
            for c in cs
        ),
        "Label balance"
    )

    r = {}

    for g,c in enumerate(cs):
        for v,t in enumerate(c["answers"]):
            for l in range(2):
                r[g,v,l] = {
                    "target": t,
                    "selected": "TRUE" if l else "FALSE",
                    "yes_minus_no": 1 if l else -1
                }

    s = summarize(r)

    require(
        s["positive_question_shifts"] == 24
        and s["correct"] == 24
        and s["transitions"]["no_to_yes"] == 24,
        "Position-only synthetic control"
    )

    for g,c in enumerate(cs):
        for v,t in enumerate(c["answers"]):
            for l in range(2):
                r[g,v,l] = {
                    "target": t,
                    "selected": t,
                    "yes_minus_no":
                        1 if t == "TRUE" else -1
                }

    s = summarize(r)

    require(
        s["correct"] == 48
        and s["zero_question_shifts"] == 24
        and not s["descriptive_screen_met"],
        "Layout-invariant synthetic control"
    )

    print("[PASS] Synthetic controls")


selftest()

from stage5 import settings
from selfedit.comparison import protocol as p
from selfedit.native import canary
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import psutil

versions = settings()

parent = (
    DEV / "evidence" /
    "SELF-EDIT-Stage10A-BoolQ24-v1"
)

require(
    a.sha(parent / "plan.json") ==
    "598868ba663c74e0fea2cbaf5f2341572f8ee33f813a2ba622464cd18ce141a4",
    "Parent plan mismatch"
)

require(
    a.sha(parent / "manifest.json") ==
    "9ab53730af5decda394b4e71d11f7528ef90c21845ad825726e3889f86d25979",
    "Parent manifest mismatch"
)

prev = a.load(parent / "plan.json")

snapshot = (
    DEV / "cache/huggingface/hub" /
    "models--Qwen--Qwen2.5-1.5B-Instruct" /
    "snapshots" / p.REVISION
)

hashes, expected = p.checkpoint(
    snapshot,
    DEV / "logs/Stage6B-checkpoint/checkpoint_manifest.json"
)

require(
    hashes == prev["checkpoint_hashes"]
    and expected == prev["expected_parameters"]
    and versions == prev["packages"],
    "Checkpoint or environment mismatch"
)

print("[PASS] Frozen checkpoint verified")

tok = AutoTokenizer.from_pretrained(
    str(snapshot),
    local_files_only=True,
    trust_remote_code=False,
    use_fast=True
)

cs = cases()
specs = []

for g,c in enumerate(cs):

    rows = b.specs_for(c,tok)

    require(
        rows is not None and len(rows) == 4,
        "Tokenizer admission"
    )

    for s in rows:
        specs.append(dict(s,group=g,id=len(specs)))

require(len(specs) == 48, "Scope mismatch")

def admission():

    require(torch.cuda.is_available(), "CUDA unavailable")

    torch.cuda.set_device(0)

    require(
        torch.cuda.get_device_name(0) ==
        "NVIDIA GeForce RTX 4060 Laptop GPU"
        and torch.cuda.is_bf16_supported(
            including_emulation=False
        ),
        "GPU mismatch"
    )

    ram = psutil.virtual_memory().available / 2**30
    vram = torch.cuda.mem_get_info(0)[0] / 2**30

    print(
        f"Admission RAM {ram:.3f} GiB; "
        f"VRAM {vram:.3f} GiB"
    )

    require(
        ram >= 3.5 and vram >= 5,
        "Insufficient headroom"
    )


admission()

plan = {
    "schema": "selfedit.stage12d.fixed-diagnostic.v1",
    "source_sha": a.sha(Path(__file__)),
    "checkpoint_hashes": hashes,
    "expected_parameters": expected,
    "packages": versions,
    "cases": cs,
    "specs": specs,
    "policy": {
        "calls": 48,
        "primary": "Yes-minus-No logit shift under layout swap",
        "descriptive_screen": "At least 10/12 positive group means",
        "model_frozen": True,
        "interventions": False,
        "training": False,
        "adaptive_selection": False
    }
}

key = a.digest(plan)

approval = "APPROVE DIAGNOSTIC48 " + key

print("Plan SHA-256:", key)
print(approval)

require(
    input("Paste ENTIRE approval line > ").strip()
    == approval,
    "Approval mismatch"
)

admission()

OUT.mkdir()

a.save(OUT / "plan.json", plan)

a.save(
    OUT / "release.json",
    {"plan_sha": key, "phrase": approval}
)

shutil.copyfile(
    Path(__file__),
    OUT / "stage12d.py"
)

records = {}
start = time.perf_counter()

try:

    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(11)

    torch.use_deterministic_algorithms(True)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.cuda.set_per_process_memory_fraction(
        0.75,
        device=0
    )

    torch.cuda.reset_peak_memory_stats(0)

    model, info = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map={"":"cuda:0"},
        output_loading_info=True,
        attn_implementation="eager"
    )

    require(
        type(model).__name__ == "Qwen2ForCausalLM"
        and not any(
            info.get(k) for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs"
            )
        )
        and all(
            getattr(model.config,k) == v
            for k,v in p.CONFIG.items()
        ),
        "Model load integrity"
    )

    model.eval().requires_grad_(False)

    before = canary._state(model)

    p.state_check(before,expected)

    a.save(OUT / "before.json",before)

    for s in specs:

        with torch.inference_mode():

            x = torch.tensor(
                [s["ids"]],
                dtype=torch.long,
                device="cuda:0"
            )

            o = model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
                output_hidden_states=False,
                output_attentions=False
            )

            require(
                tuple(o.logits.shape) == (1,1,a.VOCAB),
                "Logit shape"
            )

            raw = (
                o.logits[0,-1]
                .float().cpu().numpy()
                .astype("<f4",copy=False)
                .tobytes()
            )

            del o

        torch.cuda.synchronize(0)

        require(
            torch.cuda.max_memory_reserved(0)
            <= 6*2**30,
            "VRAM cap"
        )

        result = b.score(raw,s)

        arr = np.frombuffer(raw,dtype="<f4")

        vals = {
            label: float(arr[t])
            for label,t in zip(
                s["order"],s["legal"]
            )
        }

        records[
            s["group"],s["variant"],s["layout"]
        ] = {
            "target": s["target"],
            "selected": result["selected"],
            "yes_minus_no":
                vals["TRUE"] - vals["FALSE"]
        }

        (OUT / f"view-{s['id']:03d}.f32").write_bytes(raw)

        if len(records) % 4 == 0:
            print(
                f"Completed {len(records)//4}/12 groups",
                flush=True
            )

    after = canary._state(model)

    require(before == after,"Model state changed")

    a.save(OUT / "after.json",after)

    summary = summarize(records)

    a.save(OUT / "summary.json",summary)

    a.save(
        OUT / "status.json",
        {
            "status": "complete",
            "calls": len(records),
            "peak_reserved":
                torch.cuda.max_memory_reserved(0),
            "seconds": time.perf_counter()-start
        }
    )

    replay = {}

    for s in specs:

        raw = (
            OUT / f"view-{s['id']:03d}.f32"
        ).read_bytes()

        result = b.score(raw,s)

        arr = np.frombuffer(raw,dtype="<f4")

        vals = {
            label: float(arr[t])
            for label,t in zip(
                s["order"],s["legal"]
            )
        }

        replay[
            s["group"],s["variant"],s["layout"]
        ] = {
            "target": s["target"],
            "selected": result["selected"],
            "yes_minus_no":
                vals["TRUE"] - vals["FALSE"]
        }

    require(
        summarize(replay) == summary,
        "Saved-vector replay mismatch"
    )

    a.save(OUT / "manifest.json",a.inventory(OUT))

    print("\n===== SCIENTIFIC RESULTS =====")
    print(json.dumps(summary,indent=2))
    print("[PASS] Saved-vector replay")
    print("[PASS] Model state unchanged")
    print("STAGE 12D COMPLETE")

except BaseException as e:

    a.save(
        OUT / "abort.json",
        {
            "error": type(e).__name__,
            "message": str(e)[:1500],
            "completed_views": len(records)
        }
    )

    raise
