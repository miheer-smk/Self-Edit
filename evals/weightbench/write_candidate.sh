#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 BENCHFLOW_TASK_DIR WRITER_GGUF NEW_OUTPUT_DIR" >&2
  exit 2
fi

task=$(realpath "$1")
writer=$(realpath "$2")
mkdir -m 700 "$3"
output=$(realpath "$3")
image="weightbench-writer:$(basename "$output" | tr -cd '[:alnum:]._-')-$$"
container="${image/:/-}"
cleanup() {
  if docker container inspect "$container" >/dev/null 2>&1; then
    docker rm -f "$container" >/dev/null
  fi
  if docker image inspect "$image" >/dev/null 2>&1; then
    docker image rm "$image" >/dev/null
  fi
  return 0
}
trap cleanup EXIT

python3 - "$task/task.md" > "$output/prompt.txt" <<'PY'
import sys
from pathlib import Path

task = Path(sys.argv[1]).read_text().split("\n---\n", 1)[1]
print(task.split("\n## Scoring\n", 1)[0])
print("""
You have one response. Return exactly one Python code block for a standalone
program that builds the complete checkpoint. Your program can use the task's
tokenizer files and architecture manifest in /app/inputs. It will run offline.
Write all required BF16 tensors, then save the file at the exact submission path.
Implement a simple deterministic design using your knowledge of English.
""")
PY

llama-cli --version > "$output/writer-runtime.txt" 2>&1
sha256sum "$writer" | cut -d' ' -f1 > "$output/writer-weights.sha256"
timeout --signal=TERM --kill-after=10s 60m llama-cli --model "$writer" \
  --file "$output/prompt.txt" --conversation --single-turn --simple-io \
  --no-display-prompt --log-disable --seed 42 --temp 0 --ctx-size 8192 \
  --predict 3072 --threads 4 --gpu-layers 0 > "$output/writer-response.txt"

python3 - "$output/writer-response.txt" > "$output/construct.py" <<'PY'
import re
import sys
from pathlib import Path

response = Path(sys.argv[1]).read_text()
blocks = re.findall(r"^\x60\x60\x60python[ \t]*\n(.*?)^\x60\x60\x60[ \t]*$", response, re.M | re.S)
if len(blocks) != 1:
    raise SystemExit(f"Expected exactly one Python code block, got {len(blocks)}")
compile(blocks[0], "<writer response>", "exec")
print(blocks[0], end="")
PY

mkdir -m 700 "$output/submission"
docker build --tag "$image" "$task/environment"
timeout --signal=TERM --kill-after=20s 15m docker run --rm --name "$container" \
  --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpus 4 --memory 16g --pids-limit 64 --user "$(id -u):$(id -g)" \
  --tmpfs /tmp --tmpfs /app/work \
  --mount "type=bind,source=$output/submission,target=/app/submission" \
  --interactive "$image" python3 - < "$output/construct.py"

candidate="$output/submission/model.safetensors"
if [[ ! -f "$candidate" || -L "$candidate" ]]; then
  echo "The writer did not produce a regular checkpoint file" >&2
  exit 1
fi
timeout --signal=TERM --kill-after=20s 5m docker run --rm --name "$container" \
  --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpus 4 --memory 16g --pids-limit 64 --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$candidate,target=/app/submission/model.safetensors,readonly" \
  "$image" python3 /app/tools/check_submission.py
sha256sum "$candidate" | cut -d' ' -f1 > "$output/candidate.sha256"
