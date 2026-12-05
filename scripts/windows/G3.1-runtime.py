import json
import hashlib
import os
import time
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict

import psutil
import torch
import transformers

from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from selfedit.inspection import describe

ROOT = Path(r"E:\SELF-EDIT-Dev")

MANIFEST = (
    ROOT / "logs"
    / "G2.1-20261204T144026783782Z"
    / "checkpoint_manifest.json"
)

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

repo = manifest["repository"]
revision = manifest["revision"]

assert repo == "Qwen/Qwen2.5-0.5B-Instruct"
assert revision == "7ae557604adf67be50417f59c2c2f167def9a775"
assert torch.cuda.is_available()

GIB = 1024**3

ram_available = psutil.virtual_memory().available / GIB
gpu_free, gpu_total = torch.cuda.mem_get_info()

print("Available RAM GiB:", round(ram_available, 3))
print("Available GPU GiB:", round(gpu_free / GIB, 3))

assert ram_available >= 3.5, "Close unnecessary applications."
assert gpu_free / GIB >= 4.0, "Insufficient GPU headroom."

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print("\n===== RESUMING PINNED CHECKPOINT DOWNLOAD =====")

required = {
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json"
}

optional = {
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja"
}

remote_files = {
    item["name"]: item
    for item in manifest["repository_files"]
}

assert required.issubset(remote_files)

selected = sorted(
    (required | optional).intersection(remote_files)
)

snapshot = Path(snapshot_download(
    repo_id=repo,
    revision=revision,
    allow_patterns=selected,
    token=False,
    max_workers=2
))

print("Local checkpoint:", snapshot)

def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

local_hashes = {}

for name in selected:
    path = snapshot / name
    assert path.is_file(), f"Missing file: {name}"

    actual = file_hash(path)
    local_hashes[name] = actual

    expected = remote_files[name].get("lfs_sha256")
    if expected:
        assert actual == expected, f"Hash mismatch: {name}"

    expected_size = remote_files[name].get("size")
    if expected_size is not None:
        assert path.stat().st_size == expected_size

assert remote_files["model.safetensors"].get("lfs_sha256")
assert local_hashes["config.json"] == manifest["config_sha256"]

print("[PASS] Checkpoint file integrity")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

config = json.loads(
    (snapshot / "config.json").read_text(encoding="utf-8")
)

print("\n===== LOADING REAL QWEN MODEL =====")

torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    str(snapshot),
    local_files_only=True,
    trust_remote_code=False
)

model, loading = AutoModelForCausalLM.from_pretrained(
    str(snapshot),
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    low_cpu_mem_usage=True,
    attn_implementation="eager",
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True,
    output_loading_info=True
)

model.eval()
torch.cuda.synchronize()

load_seconds = time.perf_counter() - started

print("Loading information:", loading)

for key in (
    "missing_keys",
    "unexpected_keys",
    "mismatched_keys",
    "error_msgs"
):
    assert not loading.get(key), f"Checkpoint loading issue: {key}"

print("Model class:", type(model).__name__)
print("Load time seconds:", round(load_seconds, 3))

assert type(model).__name__ == "Qwen2ForCausalLM"

print("\n===== LIVE PARAMETER INSPECTION =====")

params = dict(model.named_parameters(remove_duplicate=False))
catalog = describe(config, params.items())

assert catalog.layout == "dense"

expected = {
    p["name"]: p
    for p in manifest["parameters"]
}

live = {
    p.name: p
    for p in catalog.parameters
}

assert set(expected).issubset(live)

for name, item in expected.items():
    assert live[name].shape == tuple(item["shape"]), name
    assert live[name].dtype == item["dtype"], name

extra = set(live) - set(expected)

if extra:
    assert extra == {"lm_head.weight"}
    a = params["lm_head.weight"]
    b = params["model.embed_tokens.weight"]

    assert a.data_ptr() == b.data_ptr()
    assert a.shape == b.shape
    assert a.stride() == b.stride()

assert all(p.device.type == "cuda" for p in params.values())
assert all(p.dtype == torch.bfloat16 for p in params.values())

print("Stored checkpoint entries:", len(expected))
print("Live parameter names:", len(live))
print("Extra tied parameter names:", sorted(extra))

for layer in range(24):
    projection = catalog.projection(layer, "down")
    assert projection.parameter.shape == (896, 4864)

print("[PASS] All 24 live down projections")

def tensor_hash(tensor):
    raw = (
        tensor.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
    )
    return hashlib.sha256(memoryview(raw)).hexdigest()

def state_hashes():
    torch.cuda.synchronize()
    return {
        name: tensor_hash(param)
        for name, param in sorted(params.items())
    }

def buffer_hashes():
    return {
        name: tensor_hash(buf)
        for name, buf in sorted(model.named_buffers())
    }

print("\n===== RECORDING ORIGINAL STATE =====")

before = state_hashes()
buffers_before = buffer_hashes()

text = "Read-only runtime instrumentation check."

inputs = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False
)

inputs = {
    key: value.to("cuda:0")
    for key, value in inputs.items()
}

tokens = inputs["input_ids"].shape[1]

def forward():
    with torch.inference_mode():
        result = model(
            **inputs,
            use_cache=False,
            return_dict=True
        ).logits

    torch.cuda.synchronize()
    assert torch.isfinite(result).all().item()

    return result.detach().cpu()

print("\n===== BASELINE FORWARD PASS =====")

baseline = forward()

print("Input tokens:", tokens)
print("Logits shape:", tuple(baseline.shape))
print("Next token ID:", int(baseline[0, -1].argmax()))

observations = []
handles = []

def make_hook(layer):
    def hook(module, args, output):
        observations.append({
            "layer": layer,
            "input_shape": list(args[0].shape),
            "output_shape": list(output.shape),
            "dtype": str(output.dtype),
            "device": str(output.device)
        })
    return hook

print("\n===== INSTRUMENTED FORWARD PASS =====")

try:
    for layer in range(24):
        module = model.get_submodule(
            f"model.layers.{layer}.mlp.down_proj"
        )

        handles.append(
            module.register_forward_hook(make_hook(layer))
        )

    observed = forward()

finally:
    for handle in handles:
        handle.remove()

assert len(observations) == 24
assert [o["layer"] for o in observations] == list(range(24))

for item in observations:
    assert item["input_shape"] == [1, tokens, 4864]
    assert item["output_shape"] == [1, tokens, 896]

assert baseline.shape == observed.shape
assert baseline.dtype == observed.dtype
assert tensor_hash(baseline) == tensor_hash(observed), \
    "Instrumentation changed output bytes"

print("[PASS] All 24 layers observed")
print("[PASS] Baseline and instrumented logits byte-identical")

print("\n===== PARAMETER INTEGRITY =====")

after = state_hashes()
buffers_after = buffer_hashes()

assert before == after, "Model parameters changed"
assert buffers_before == buffers_after, "Model buffers changed"

print("[PASS] All parameter bytes unchanged")
print("[PASS] Registered buffer bytes unchanged")

peak_allocated = torch.cuda.max_memory_allocated() / GIB
peak_reserved = torch.cuda.max_memory_reserved() / GIB

print("\n===== MEMORY RESULTS =====")
print("Peak PyTorch allocated GiB:", round(peak_allocated, 3))
print("Peak PyTorch reserved GiB:", round(peak_reserved, 3))

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

out = ROOT / "logs" / f"G3.1-{stamp}"
out.mkdir(parents=True, exist_ok=False)

report = {
    "gate": "G3.1",
    "status": "PASS",
    "scope": "read_only_runtime_verification",
    "repository": repo,
    "revision": revision,
    "checkpoint_hashes": local_hashes,
    "checkpoint_path": str(snapshot),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "dtype": "bfloat16",
    "load_seconds": load_seconds,
    "input_token_ids": inputs["input_ids"].cpu().tolist(),
    "architecture": manifest["architecture"],
    "live_parameters": [asdict(p) for p in catalog.parameters],
    "layer_observations": observations,
    "parameter_hashes_before": before,
    "parameter_hashes_after": after,
    "buffer_hashes_before": buffers_before,
    "buffer_hashes_after": buffers_after,
    "baseline_logits_sha256": tensor_hash(baseline),
    "instrumented_logits_sha256": tensor_hash(observed),
    "peak_allocated_gib": peak_allocated,
    "peak_reserved_gib": peak_reserved,
    "weights_modified": False,
    "scientific_experiments_run": False
}

(out / "runtime_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nEvidence directory:", out)
print("REAL QWEN RUNTIME VERIFICATION: PASS")
