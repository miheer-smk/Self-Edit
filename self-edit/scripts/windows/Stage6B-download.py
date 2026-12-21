import hashlib
import json
import re
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

DEV = Path(r"E:\SELF-EDIT-Dev")
REPO = "Qwen/Qwen2.5-1.5B-Instruct"

WEIGHT_SHA = (
    "dd924a11b4c220f385b51ffa522daea7c9"
    "f3d850e31b162bb5661df483c6d3ee"
)

FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt"
]

OUT = DEV / "logs" / "Stage6B-checkpoint"
OUT.mkdir(parents=True, exist_ok=True)

PIN = OUT / "download_plan.json"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)

assert shutil.disk_usage(DEV).free >= 8 * 1024**3, \
    "Insufficient disk headroom"

api = HfApi()

print("\n===== PINNING LARGER QWEN CHECKPOINT =====")

if PIN.exists():
    plan = json.loads(PIN.read_text(encoding="utf-8"))
    print("Reusing previously pinned download plan.")
else:
    info = api.model_info(REPO, files_metadata=True, token=False)
    revision = info.sha

    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    info = api.model_info(
        REPO,
        revision=revision,
        files_metadata=True,
        token=False
    )

    assert info.sha == revision
    assert info.card_data.to_dict()["license"] == "apache-2.0"

    siblings = {x.rfilename: x for x in info.siblings}
    assert set(FILES).issubset(siblings)

    metadata = {}

    for name in FILES:
        item = siblings[name]
        lfs = getattr(item, "lfs", None)

        metadata[name] = {
            "bytes": item.size,
            "lfs_sha256": getattr(lfs, "sha256", None)
        }

    assert metadata["model.safetensors"]["lfs_sha256"] == WEIGHT_SHA

    plan = {
        "repository": REPO,
        "revision": revision,
        "license": "apache-2.0",
        "files": metadata
    }

    save(PIN, plan)

assert plan["repository"] == REPO
assert plan["license"] == "apache-2.0"
assert re.fullmatch(r"[0-9a-f]{40}", plan["revision"])
assert set(plan["files"]) == set(FILES)
assert plan["files"]["model.safetensors"]["lfs_sha256"] == WEIGHT_SHA

print("Repository:", REPO)
print("Pinned revision:", plan["revision"])
print("License:", plan["license"])
print("Download plan:", PIN)
print("Weight size GB:",
      round(plan["files"]["model.safetensors"]["bytes"] / 1e9, 3))

print("\n===== DOWNLOADING PINNED MODEL =====")

snapshot = Path(snapshot_download(
    repo_id=REPO,
    revision=plan["revision"],
    allow_patterns=FILES,
    max_workers=2,
    token=False
))

print("\n===== VERIFYING DOWNLOADED FILES =====")

hashes = {}

for name in FILES:
    path = snapshot / name
    expected = plan["files"][name]

    assert path.is_file(), name

    if expected["bytes"] is not None:
        assert path.stat().st_size == expected["bytes"], name

    actual = sha(path)

    if expected["lfs_sha256"]:
        assert actual == expected["lfs_sha256"], name

    hashes[name] = actual

    print("[PASS]", name)

assert hashes["model.safetensors"] == WEIGHT_SHA

config = json.loads(
    (snapshot / "config.json").read_text(encoding="utf-8")
)

assert config["model_type"] == "qwen2"
assert config["num_hidden_layers"] == 28
assert config["hidden_size"] == 1536
assert config["intermediate_size"] == 8960

print("\n===== CHECKPOINT ARCHITECTURE =====")

for key in [
    "model_type",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size"
]:
    print(key + ":", config[key])

report = {
    "repository": REPO,
    "revision": plan["revision"],
    "license": plan["license"],
    "snapshot": str(snapshot),
    "hashes": hashes,
    "config": config,
    "model_loaded": False,
    "inference_performed": False,
    "weights_modified": False
}

REPORT = OUT / "checkpoint_manifest.json"

if REPORT.exists():
    assert json.loads(REPORT.read_text(encoding="utf-8")) == report
else:
    save(REPORT, report)

print("\n===== FINAL RESULT =====")
print("Checkpoint:", snapshot)
print("Manifest:", REPORT)
print("Manifest SHA-256:", sha(REPORT))
print("STAGE 6B CHECKPOINT ACQUISITION: PASS")
print("No model inference or weight modifications.")
