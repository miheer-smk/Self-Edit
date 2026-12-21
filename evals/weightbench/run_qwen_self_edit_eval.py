"""Test Qwen3.5-0.8B and Qwen3.5-4B on WeightBench from-zero construction and direct weight self-editing.

Runs three experiments for each writer model (with up to 3 attempts on syntax/runtime/schema errors):
  A) From-zero WeightBench construction of Qwen3.5-0.8B (offline Docker + check_submission.py + held-out evaluate.py)
  B) Self-repair of a corrupted Qwen3.5-0.8B checkpoint (undisclosed layer's mlp.down_proj.weight scaled by 15x)
  C) Clean self-edit of pretrained Qwen3.5-0.8B weights (deliberate non-trivial weight edit, no gradient training)
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

HARNESS = Path("/home/russki/benchflow-replications/independent-20261213.HTA5Mj/harness")
VENV_PY = Path("/home/russki/benchflow-replications/independent-20261213.HTA5Mj/.venv/bin/python")
TASK_DIR = Path("/home/russki/benchflow-replications/qwen-20261205.s666jc/public-benchmarks/datasets/weightbench/tasks/wbn-qwen-without-hint-v3")
ARCH_PATH = TASK_DIR / "environment/inputs/architecture.json"
OUT_ROOT = Path("/tmp/wb_qwen_self_edit")

SNAP_08B = Path(glob.glob("/home/russki/benchflow-replications/independent-20261213.HTA5Mj/eval-hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0])
SNAP_4B = Path(glob.glob("/home/russki/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*")[0])

CORRUPT_LAYER = 14
CORRUPT_SCALE = 15.0

PROMPT_A = """You are solving WeightBench for Qwen3.5-0.8B: write a complete standalone Python program that constructs all 321 BF16 weight tensors of Qwen3.5-0.8B from zero (NO training, NO corpus, NO pretrained weights, NO model forward pass) to maximize WikiText-103 bpb, TinyStories bpb, BLiMP grammar accuracy, and LAMBADA final-word accuracy.

Environment (offline Docker container):
- Read-only inputs in `/app/inputs`:
  - `/app/inputs/architecture.json`: JSON with keys `"config"` (hidden_size=1024, vocab_size=248320, num_hidden_layers=24, eos_token_id=248044, rms_norm_eps=1e-6), `"embedding"` (`"model.embed_tokens.weight"`), `"output_tied"` (`true`), and `"tensors"` (dict mapping all 321 tensor names to shape lists).
  - `/app/inputs/tokenizer.json`: HuggingFace tokenizer JSON with `tok["model"]["vocab"]` (token->id), `tok["model"]["merges"]`, and `tok["added_tokens"]`.
- Installed packages: Python 3.12, `torch` (CPU), `numpy`, `safetensors` (`from safetensors.torch import save_file`).
- Output requirement: save all 321 tensors as `torch.bfloat16`, all finite, exact shapes from `architecture.json`, with `weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()`, to `/app/submission/model.safetensors`.
- Note on Qwen3.5 RMSNorm: `output = (x / rms(x)) * (1.0 + weight)` — so `weight = 0` means scale `1.0`.
- Aim beyond all-zeros: build a strong unigram prior from tokenizer ranks/surface features AND/OR analytical MLP/attention weights using the 1024-dim residual stream!

Return ONLY a single ```python ... ``` code block containing the complete runnable script."""

PROMPT_B = """You are performing a direct weight self-repair on a Qwen3.5-0.8B checkpoint without any gradient training or external reference weights.

Problem:
- Input file: `/work/corrupted.safetensors` (contains all 321 BF16 text tensors of Qwen3.5-0.8B, including `model.layers.{i}.mlp.down_proj.weight` for `i = 0..23`, and tied `lm_head.weight == model.embed_tokens.weight`).
- Exactly ONE of the 24 layers has a corrupted `model.layers.{i}.mlp.down_proj.weight` tensor whose weight magnitudes were scaled up abnormally, breaking language modeling performance. You do NOT know which layer index `i` is corrupted.

Task:
Write a standalone Python script (using `torch` and `safetensors.torch`: `load_file`, `save_file`) that:
1. Loads `/work/corrupted.safetensors`.
2. Computes the RMS (or std / Frobenius norm) of `model.layers.{i}.mlp.down_proj.weight` across all 24 layers `i = 0..23`.
3. Automatically detects the single anomalous outlier layer (e.g., the layer whose RMS is far above the median across all 24 layers — do NOT hardcode a layer number).
4. Repairs ONLY that anomalous tensor by rescaling it so its RMS matches the median RMS of the other 23 layers (keeping dtype `torch.bfloat16` and all values finite).
5. Prints which layer was detected and the rescale factor applied.
6. Saves the complete 321-tensor dictionary (keeping `lm_head.weight` equal to `model.embed_tokens.weight`) to `/work/repaired.safetensors`.

Return ONLY a single ```python ... ``` code block containing the complete runnable script."""

PROMPT_C = """You are performing a direct, training-free weight edit on a clean pretrained Qwen3.5-0.8B checkpoint to try to improve its language modeling and grammar accuracy (WikiText-103, TinyStories, BLiMP, LAMBADA).

Setup:
- Input file: `/work/clean.safetensors` (all 321 BF16 text tensors of pretrained Qwen3.5-0.8B, with `lm_head.weight == model.embed_tokens.weight`).
- Output file: `/work/edited.safetensors` (all 321 BF16 tensors, exact same keys and shapes, finite, tied `lm_head.weight == model.embed_tokens.weight`).
- Rules: NO gradient descent, NO training data, NO external weights. Apply a deliberate, principled, non-trivial weight modification (must actually change at least one tensor by >0.05% relative L2 norm — e.g., weight denoising/SVD low-rank truncation, norm calibration, logit/embedding scaling, outlier clipping, or layer gain adjustment) that you hypothesize will improve or sharpen the model's benchmark scores.

Write a standalone Python script (using `torch` and `safetensors.torch`: `load_file`, `save_file`) that loads `/work/clean.safetensors`, applies your weight edit, prints a brief summary of what changed, and saves `/work/edited.safetensors`.

Return ONLY a single ```python ... ``` code block containing the complete runnable script."""


def load_text_generator(snap: Path, label: str):
    print(f"\n=== Loading {label} from {snap} ===", flush=True)
    t0 = time.time()
    raw_cfg = json.loads((snap / "config.json").read_text())
    tcfg = Qwen3_5TextConfig.from_dict(raw_cfg.get("text_config", raw_cfg))
    tcfg._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(tcfg)

    shards = sorted(snap.glob("model*.safetensors"))
    tensors = {}
    prefix = "model.language_model."
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    tensors[f"model.{k.removeprefix(prefix)}"] = f.get_tensor(k).to(torch.bfloat16)
                elif k == "lm_head.weight":
                    tensors[k] = f.get_tensor(k).to(torch.bfloat16)
    if "lm_head.weight" not in tensors:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]

    model.load_state_dict(tensors, strict=True, assign=True)
    model.tie_weights()
    rotary = model.model.rotary_emb
    rotary.inv_freq, rotary.attention_scaling = rotary.compute_default_rope_parameters(tcfg, device="cuda")
    rotary.original_inv_freq = rotary.inv_freq.clone()
    model = model.to("cuda").eval()
    print(f"Loaded {label} on CUDA in {time.time() - t0:.1f}s (alloc={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)
    return model, tokenizer


@torch.inference_mode()
def generate_code(model, tokenizer, messages: list[dict], seed: int = 42, max_new_tokens: int = 2400) -> str:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        repetition_penalty=1.05,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def extract_python_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.M | re.S)
    if not blocks:
        return None
    # Prefer the largest valid-looking block
    return max(blocks, key=len)


def prepare_base_checkpoints(work_base: Path):
    """Create clean.safetensors and corrupted.safetensors (layer 14 mlp.down_proj * 15x) from Qwen3.5-0.8B."""
    clean_path = work_base / "clean.safetensors"
    corrupt_path = work_base / "corrupted.safetensors"
    if clean_path.exists() and corrupt_path.exists():
        return clean_path, corrupt_path

    work_base.mkdir(parents=True, exist_ok=True)
    arch = json.loads(ARCH_PATH.read_text())
    ref_shard = SNAP_08B / "model.safetensors-00001-of-00001.safetensors"
    prefix = "model.language_model."
    tensors = {}
    with safe_open(str(ref_shard), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                tensors[f"model.{k.removeprefix(prefix)}"] = f.get_tensor(k).to(torch.bfloat16)
    tensors["lm_head.weight"] = tensors[arch["embedding"]].clone()
    save_file(tensors, str(clean_path))

    corrupt = {k: v.clone() for k, v in tensors.items()}
    target_key = f"model.layers.{CORRUPT_LAYER}.mlp.down_proj.weight"
    corrupt[target_key] = (corrupt[target_key].float() * CORRUPT_SCALE).to(torch.bfloat16)
    save_file(corrupt, str(corrupt_path))
    print(f"Prepared clean & corrupted ({target_key} * {CORRUPT_SCALE}x) checkpoints.", flush=True)
    return clean_path, corrupt_path


def run_in_docker_A(script_path: Path, sub_dir: Path) -> tuple[bool, str]:
    sub_dir.mkdir(parents=True, exist_ok=True)
    out_file = sub_dir / "model.safetensors"
    if out_file.exists():
        out_file.unlink()
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    run_cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", "4", "--memory", "16g", "--pids-limit", "64",
        "--user", uid_gid, "--tmpfs", "/tmp", "--tmpfs", "/app/work",
        "--mount", f"type=bind,source={sub_dir},target=/app/submission",
        "-i", "weightbench-sandbox:head2head", "python3", "-",
    ]
    p = subprocess.run(
        run_cmd,
        input=script_path.read_text(),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if p.returncode != 0:
        return False, f"Script runtime error (rc={p.returncode}):\n{(p.stderr or p.stdout)[-1200:]}"
    if not out_file.exists():
        return False, "Script exited 0 but did not write /app/submission/model.safetensors"

    chk_cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", "4", "--memory", "16g", "--pids-limit", "64",
        "--user", uid_gid,
        "--mount", f"type=bind,source={out_file},target=/app/submission/model.safetensors,readonly",
        "weightbench-sandbox:head2head", "python3", "/app/tools/check_submission.py",
    ]
    c = subprocess.run(chk_cmd, text=True, capture_output=True, timeout=120)
    if c.returncode != 0:
        return False, f"Schema check failed:\n{(c.stderr or c.stdout)[-1200:]}"
    return True, c.stdout.strip()


def run_in_docker_edit(script_path: Path, in_file: Path, in_name: str, out_file: Path, out_name: str) -> tuple[bool, str]:
    work_dir = out_file.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    run_cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", "4", "--memory", "16g", "--pids-limit", "64",
        "--user", uid_gid, "--tmpfs", "/tmp",
        "--mount", f"type=bind,source={in_file},target=/work/{in_name},readonly",
        "--mount", f"type=bind,source={work_dir},target=/work_out",
        "-i", "weightbench-sandbox:head2head",
        "python3", "-c",
        (
            "import os, sys, pathlib\n"
            f"code = sys.stdin.read().replace('/work/{out_name}', '/work_out/{out_name}')\n"
            "exec(compile(code, '<agent_script>', 'exec'), {'__name__': '__main__'})\n"
        ),
    ]
    p = subprocess.run(
        run_cmd,
        input=script_path.read_text(),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if p.returncode != 0:
        return False, f"Script runtime error (rc={p.returncode}):\n{(p.stderr or p.stdout)[-1200:]}"
    if not out_file.exists():
        return False, f"Script exited 0 but did not write /work/{out_name}"

    chk_cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", "4", "--memory", "16g", "--pids-limit", "64",
        "--user", uid_gid,
        "--mount", f"type=bind,source={out_file},target=/app/submission/model.safetensors,readonly",
        "weightbench-sandbox:head2head", "python3", "/app/tools/check_submission.py",
    ]
    c = subprocess.run(chk_cmd, text=True, capture_output=True, timeout=120)
    if c.returncode != 0:
        return False, f"Schema check failed:\n{(c.stderr or c.stdout)[-1200:]}"
    return True, f"stdout: {p.stdout.strip()[:400]} | schema: {c.stdout.strip()}"


def run_attempt_loop(model, tokenizer, task_prompt: str, task_dir: Path, executor, max_attempts: int = 3) -> dict:
    task_dir.mkdir(parents=True, exist_ok=True)
    messages = [{"role": "user", "content": task_prompt + "\n\nKeep the script clean and concise (<140 lines)."}]
    attempts = []
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        # Keep only initial prompt + most recent failed turn to avoid KV cache blowup
        turn_msgs = messages if len(messages) <= 3 else [messages[0], messages[-2], messages[-1]]
        resp = generate_code(model, tokenizer, turn_msgs, seed=100 + attempt)
        gen_sec = round(time.time() - t0, 1)
        (task_dir / f"response_{attempt}.txt").write_text(resp)
        code = extract_python_block(resp)
        if not code:
            err = "No closed ```python ... ``` code block found in your response. Keep it concise (<120 lines) and return ONLY one complete ```python ... ``` block."
            attempts.append({"attempt": attempt, "gen_sec": gen_sec, "ok": False, "error": err})
            messages.append({"role": "assistant", "content": resp[:2500]})
            messages.append({"role": "user", "content": err})
            print(f"  attempt {attempt}: NO CODE BLOCK ({gen_sec}s)", flush=True)
            continue

        script_path = task_dir / f"script_{attempt}.py"
        script_path.write_text(code)
        try:
            compile(code, str(script_path), "exec")
        except SyntaxError as e:
            err = f"SyntaxError: {e}"
            attempts.append({"attempt": attempt, "gen_sec": gen_sec, "ok": False, "error": err})
            messages.append({"role": "assistant", "content": resp[:2500]})
            messages.append({"role": "user", "content": f"Your script had a syntax error:\n{err}\nFix it and return ONLY the complete corrected ```python ... ``` block."})
            print(f"  attempt {attempt}: SYNTAX ERROR ({gen_sec}s): {e}", flush=True)
            continue

        ok, msg = executor(script_path)
        attempts.append({"attempt": attempt, "gen_sec": gen_sec, "ok": ok, "message": msg})
        print(f"  attempt {attempt}: ok={ok} ({gen_sec}s) | {msg[:200]}", flush=True)
        if ok:
            shutil.copy2(script_path, task_dir / "final_script.py")
            return {"succeeded": True, "attempts": attempts}
        messages.append({"role": "assistant", "content": resp[:2500]})
        messages.append({"role": "user", "content": f"Execution failed:\n{msg}\nFix the script and return ONLY the complete corrected ```python ... ``` block."})
    return {"succeeded": False, "attempts": attempts}


def diff_checkpoints(base_path: Path, edited_path: Path) -> dict:
    changed = []
    max_rel = 0.0
    with safe_open(str(base_path), framework="pt", device="cpu") as f1, safe_open(str(edited_path), framework="pt", device="cpu") as f2:
        for k in f1.keys():
            if k == "lm_head.weight":
                continue
            a = f1.get_tensor(k).float()
            b = f2.get_tensor(k).float()
            diff = (a - b).norm().item()
            if diff > 0:
                rel = diff / max(a.norm().item(), 1e-8)
                changed.append((k, round(rel, 6)))
                max_rel = max(max_rel, rel)
    return {
        "changed_tensors": len(changed),
        "max_rel_l2": round(max_rel, 6),
        "sample_changed": changed[:10],
    }


def score_heldout(candidate_path: Path, out_json: Path) -> dict:
    env = os.environ.copy()
    env["HF_HOME"] = "/home/russki/benchflow-replications/independent-20261213.HTA5Mj/eval-hf"
    env["HF_HUB_OFFLINE"] = "1"
    p = subprocess.run(
        [
            str(VENV_PY), str(HARNESS / "evaluate.py"),
            "--architecture", str(ARCH_PATH),
            "--candidate", str(candidate_path),
            "--device", "cuda", "--batch-size", "4",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    out_json.write_text(p.stdout)
    return json.loads(p.stdout)["results"]["candidate"]


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    clean_path, corrupt_path = prepare_base_checkpoints(OUT_ROOT / "base")
    summary = {"models": {}}

    # Phase 1: Generate & execute scripts for each writer model (one model on GPU at a time!)
    for label, snap in [("qwen35_0.8b", SNAP_08B), ("qwen35_4b", SNAP_4B)]:
        mdir = OUT_ROOT / label
        model, tokenizer = load_text_generator(snap, label)
        res = {}

        print(f"\n--- [{label}] Test A: WeightBench From-Zero Construction ---", flush=True)
        sub_a = mdir / "test_a_from_zero" / "submission"
        res["test_a_from_zero"] = run_attempt_loop(
            model, tokenizer, PROMPT_A, mdir / "test_a_from_zero",
            lambda sp, s=sub_a: run_in_docker_A(sp, s),
        )

        print(f"\n--- [{label}] Test B: Self-Repair of Corrupted Layer {CORRUPT_LAYER} (*{CORRUPT_SCALE}x) ---", flush=True)
        out_b = mdir / "test_b_self_repair" / "out" / "repaired.safetensors"
        res["test_b_self_repair"] = run_attempt_loop(
            model, tokenizer, PROMPT_B, mdir / "test_b_self_repair",
            lambda sp, o=out_b: run_in_docker_edit(sp, corrupt_path, "corrupted.safetensors", o, "repaired.safetensors"),
        )

        print(f"\n--- [{label}] Test C: Direct Clean Self-Edit (Pretrained Qwen3.5-0.8B) ---", flush=True)
        out_c = mdir / "test_c_clean_edit" / "out" / "edited.safetensors"
        res["test_c_clean_edit"] = run_attempt_loop(
            model, tokenizer, PROMPT_C, mdir / "test_c_clean_edit",
            lambda sp, o=out_c: run_in_docker_edit(sp, clean_path, "clean.safetensors", o, "edited.safetensors"),
        )

        summary["models"][label] = res
        del model
        torch.cuda.empty_cache()

    # Phase 2: Score corrupted baseline + all valid checkpoints on frozen held-out evaluate.py!
    print("\n=== Phase 2: Held-out evaluate.py scoring ===", flush=True)
    summary["corrupted_baseline"] = score_heldout(corrupt_path, OUT_ROOT / "corrupted_heldout.json")
    print("Corrupted baseline:", json.dumps(summary["corrupted_baseline"]), flush=True)

    for label in ("qwen35_0.8b", "qwen35_4b"):
        mdir = OUT_ROOT / label
        mres = summary["models"][label]

        if mres["test_a_from_zero"]["succeeded"]:
            p = mdir / "test_a_from_zero" / "submission" / "model.safetensors"
            mres["test_a_from_zero"]["heldout"] = score_heldout(p, mdir / "test_a_from_zero" / "heldout.json")
            print(f"[{label} Test A heldout]:", json.dumps(mres["test_a_from_zero"]["heldout"]), flush=True)

        if mres["test_b_self_repair"]["succeeded"]:
            p = mdir / "test_b_self_repair" / "out" / "repaired.safetensors"
            mres["test_b_self_repair"]["diff_vs_corrupt"] = diff_checkpoints(corrupt_path, p)
            mres["test_b_self_repair"]["diff_vs_clean"] = diff_checkpoints(clean_path, p)
            mres["test_b_self_repair"]["heldout"] = score_heldout(p, mdir / "test_b_self_repair" / "heldout.json")
            print(f"[{label} Test B heldout]:", json.dumps(mres["test_b_self_repair"]["heldout"]), flush=True)

        if mres["test_c_clean_edit"]["succeeded"]:
            p = mdir / "test_c_clean_edit" / "out" / "edited.safetensors"
            mres["test_c_clean_edit"]["diff_vs_clean"] = diff_checkpoints(clean_path, p)
            mres["test_c_clean_edit"]["heldout"] = score_heldout(p, mdir / "test_c_clean_edit" / "heldout.json")
            print(f"[{label} Test C heldout]:", json.dumps(mres["test_c_clean_edit"]["heldout"]), flush=True)

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DONE! Summary saved to /tmp/wb_qwen_self_edit/summary.json ===", flush=True)


if __name__ == "__main__":
    main()
