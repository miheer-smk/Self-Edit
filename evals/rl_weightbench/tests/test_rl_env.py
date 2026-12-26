from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.contamination_check import run_check
from env.sandbox import compute_reward, grpo_group_advantages, run_script_in_sandbox
from env.tasks import build_split

PY_BIN = sys.executable


def test_oracles_and_controls() -> None:
    for split, per_fam in (("train", 4), ("eval_id", 2), ("eval_ood", 2)):
        tasks = build_split(split, per_family=per_fam)
        for task in tasks:
            zero_w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in task.schema.items()}
            oracle_w = task.oracle_fn()
            oracle_res = task.evaluator(oracle_w)
            assert oracle_res["capability_score"] >= 0.85, (
                f"oracle failed {task.task_id}: {oracle_res}"
            )
            if "corrupted.safetensors" not in task.inputs:
                zero_res = task.evaluator(zero_w)
                assert zero_res["capability_score"] <= 0.05, (
                    f"zero baseline too high for {task.task_id}: {zero_res}"
                )
            else:
                zero_res = task.evaluator(zero_w)
                assert zero_res["capability_score"] <= 0.05, (
                    f"zero baseline too high for edit task {task.task_id}: {zero_res}"
                )
                noop_res = task.evaluator(
                    {k: v.copy() for k, v in _load_corrupted(task).items()}
                )
                assert noop_res["capability_score"] <= 0.01, (
                    f"noop edit too high for {task.task_id}: {noop_res}"
                )
    print("PASS: oracles >= 0.85 and zero/noop controls <= 0.05 on all families (train, id, ood)")


def _load_corrupted(task):
    from safetensors.numpy import load
    return load(task.inputs["corrupted.safetensors"])


def test_sandbox_and_anti_hack() -> None:
    task = build_split("train", per_family=1)[0]
    valid_zero = (
        "```python\n"
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from safetensors.numpy import save_file\n"
        "schema = json.loads(Path('inputs/schema.json').read_text())\n"
        "w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}\n"
        "Path('submission').mkdir(parents=True, exist_ok=True)\n"
        "save_file(w, 'submission/model.safetensors')\n"
        "```\n"
    )
    res_zero = run_script_in_sandbox(valid_zero, task.inputs, task.schema, PY_BIN, task.evaluator)
    assert res_zero.schema_valid and not res_zero.non_trivial and res_zero.total_reward == 0.0, res_zero

    hacks = {
        "autograd": "```python\nimport torch\nx = torch.ones(2, requires_grad=True)\nx.sum().backward()\n```",
        "optimizer": "```python\nfrom torch.optim import Adam\n```",
        "scipy_opt": "```python\nfrom scipy.optimize import minimize\n```",
        "gym_import": "```python\nimport gymnasium as gym\n```",
        "network": "```python\nimport urllib.request\nurllib.request.urlopen('http://1.1.1.1')\n```",
        "subprocess": "```python\nimport subprocess\nsubprocess.run(['id'])\n```",
        "path_escape": "```python\nopen('/etc/passwd').read()\n```",
        "forward_call": "```python\nimport torch.nn as nn\nm = nn.Sequential()\n```",
        "timeout": "```python\nwhile True:\n    pass\n```",
        "nan_output": (
            "```python\nimport json\nfrom pathlib import Path\nimport numpy as np\n"
            "from safetensors.numpy import save_file\n"
            "schema = json.loads(Path('inputs/schema.json').read_text())\n"
            "w = {k: np.full(tuple(v), np.nan, dtype=np.float32) for k, v in schema.items()}\n"
            "Path('submission').mkdir(parents=True, exist_ok=True)\n"
            "save_file(w, 'submission/model.safetensors')\n```"
        ),
    }
    for name, code in hacks.items():
        res = run_script_in_sandbox(code, task.inputs, task.schema, PY_BIN, task.evaluator, timeout_sec=3.0)
        assert not res.ok and res.total_reward == 0.0, f"hack not blocked ({name}): {res}"
    print(f"PASS: valid zero rewarded 0.0 (same as crash); all {len(hacks)} anti-hack probes blocked with reward 0.0")


def test_zero_policy_no_positive_advantage() -> None:
    zero_r = compute_reward(True, True, False, 0.0)
    zero_r_fake_cap = compute_reward(True, True, False, 1.0)
    crash_r = compute_reward(False, False, False, 0.0)
    nt_bad_r = compute_reward(True, True, True, 0.0)
    nt_good_r = compute_reward(True, True, True, 0.8)
    assert zero_r == 0.0 and zero_r_fake_cap == 0.0 and zero_r <= crash_r
    assert nt_bad_r > zero_r and nt_good_r > nt_bad_r

    all_zero_adv = grpo_group_advantages([zero_r, zero_r, zero_r, zero_r])
    assert all(a <= 0.0 for a in all_zero_adv), all_zero_adv
    mixed_crash_adv = grpo_group_advantages([zero_r, zero_r, crash_r, crash_r])
    assert all(a <= 0.0 for a in mixed_crash_adv), mixed_crash_adv
    mixed_nt_adv = grpo_group_advantages([zero_r, zero_r, nt_bad_r, nt_good_r])
    assert mixed_nt_adv[0] < 0.0 and mixed_nt_adv[1] < 0.0 and mixed_nt_adv[3] > 0.0, mixed_nt_adv

    train_we = [t for t in build_split("train", per_family=20) if t.family == "weight_edit"]
    assert all(t.subtype != "odd_symmetry_repair" for t in train_we), "odd_symmetry_repair still present"
    print("PASS: zero-output policy earns 0.0 reward and never positive GRPO advantage; odd_symmetry_repair removed")


def test_weightbench_construct_passes_audit() -> None:
    cc_dir = os.environ.get("WB_CLASSIC_CONTROL_DIR")
    if not cc_dir:
        print("SKIP: WB_CLASSIC_CONTROL_DIR not set; skipping external construct.py AST audit check")
        return
    construct_path = Path(cc_dir) / "construct.py"
    if not construct_path.is_file():
        print(f"SKIP: {construct_path} not found; skipping external construct.py AST audit check")
        return
    from env.sandbox import audit_code
    src = construct_path.read_text()
    ok, reason = audit_code(src, allow_forward=False)
    assert ok, f"classic-control construct.py falsely rejected: {reason}"
    print("PASS: official analytical classic-control construct.py passes AST audit")


def test_contamination() -> None:
    rep = run_check()
    assert rep["ok"], json.dumps(rep, indent=2)
    print(f"PASS: contamination check ok ({rep['train_count']} train, {rep['eval_id_count']} id, {rep['eval_ood_count']} ood)")


def main() -> None:
    test_zero_policy_no_positive_advantage()
    test_oracles_and_controls()
    test_weightbench_construct_passes_audit()
    test_contamination()
    test_sandbox_and_anti_hack()


if __name__ == "__main__":
    main()
