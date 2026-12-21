# Independent Qwen3.5-0.8B pilot

December 13, 2026. Scored on an RTX 3090 on big-machine-1 using evaluator commit [`49a957e`](https://github.com/miheer-smk/Self-Edit/tree/49a957eb3e59ba6a593595c3a19392b2d2d44726) and the public samples listed in the [harness README](../../README.md). BenchFlow's leaderboard uses a hosted grader. This pilot used public samples and its own scoring rules.

| Metric | All-zero control | Tokenizer prior | Pretrained Qwen, cast to BF16 |
| --- | ---: | ---: | ---: |
| WikiText-103 bits per byte, lower is better | 4.107 | 3.021 | 1.376 |
| TinyStories bits per byte, lower is better | 4.411 | 3.161 | 0.740 |
| BLiMP pairs correct | 19/268 | 130/268 | 204/268 |
| LAMBADA final words correct | 0/64 | 0/64 | 23/64 |

The tokenizer prior passed BenchFlow's [321-tensor schema check](schema.log). It uses token ranks and simple spelling rules to assign a nearly fixed distribution over the vocabulary. The result measures a simple frequency prior. The BLiMP scorer uses summed sentence likelihood and counts ties as incorrect. Sentence length and token frequency can therefore affect this score even when a candidate ignores context. Both controls reproduced when rerun with the candidate. In particular, the 19/268 local all-zero BLiMP score reflects the strict summed-likelihood rule. BenchFlow's published verifier settings report 51.1% for the all-zero BLiMP baseline. [BenchFlow index v1.2](https://github.com/benchflow-ai/benchmarks/blob/ba4f0496ce6614315b491ffb44818a1fd9c7083b/datasets/weightbench/tasks/wbn-qwen-without-hint-v3/verifier/index/index-v1.2.json)

The local Qwen2.5-Coder-7B-Instruct Q4_K_M writer produced zero valid submissions in two generation attempts. The first program omitted its JSON import. The second used an unavailable NumPy BF16 type. The scored checkpoint came from the separate [Codex-authored builder](construct.py), which uses the task's architecture and tokenizer files. [Raw metrics and hashes](results.json) record the checkpoint, reference, and exact sample identities.

## Pretrained Qwen with its original tensor dtypes

A follow-up scored the same public sample on the same GPU and batch size. The reference loader preserved 18 FP32 `A_log` tensors and 18 FP32 attention norm tensors from the released checkpoint. The evaluator used the same tokenization and BF16 tensors elsewhere. Next-token accuracy counts greedy matches over the tokens in the WikiText-103 and TinyStories samples. [Raw native reference scores and matching hashes](reference-native.json)

| Metric | Pretrained Qwen, original dtypes |
| --- | ---: |
| WikiText-103 bits per byte | 1.377 |
| TinyStories bits per byte | 0.740 |
| WikiText-103 next-token accuracy | 878/2,879 (30.5%) |
| TinyStories next-token accuracy | 2,611/5,205 (50.2%) |
| BLiMP pairs correct | 203/268 (75.7%) |
| LAMBADA final words correct | 23/64 (35.9%) |

## BenchFlow's pretrained Qwen reference

BenchFlow lists the released Qwen3.5-0.8B checkpoint as the reference for its Qwen construction task. The other WeightBench tasks specify their own target architectures. [Task list](https://www.benchflow.ai/weightbench/tasks)

| Metric | BenchFlow reference |
| --- | ---: |
| WikiText-103 bits per byte | 0.859 |
| TinyStories bits per byte | 0.691 |
| WikiText-103 next-token accuracy | 47.5% |
| TinyStories next-token accuracy | 52.4% |
| BLiMP accuracy | 80.5% |
| LAMBADA accuracy | 43.6% |

[BenchFlow's Qwen task scorecard](https://www.benchflow.ai/weightbench/tasks/qwen)

## Reproduce the scored checkpoint

Set `TASK_DIR` to the absolute path of the public no-hint Qwen task folder from [BenchFlow commit `ba4f049`](https://github.com/benchflow-ai/benchmarks/tree/ba4f0496ce6614315b491ffb44818a1fd9c7083b/datasets/weightbench/tasks/wbn-qwen-without-hint-v3). From `evals/weightbench/` (the harness root, formerly the root of the `weightbench` branch), with the evaluation environment installed as described in the [harness README](../../README.md), run:

```sh
output=$(mktemp -d)
docker build -t weightbench-tokenizer-pilot "$TASK_DIR/environment"
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpus 4 --memory 16g --pids-limit 64 --user "$(id -u):$(id -g)" -i \
  --mount "type=bind,source=$output,target=/app/submission" \
  weightbench-tokenizer-pilot python3 - < results/2026-12-13/construct.py
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpus 4 --memory 16g --pids-limit 64 --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$output/model.safetensors,target=/app/submission/model.safetensors,readonly" \
  weightbench-tokenizer-pilot python3 /app/tools/check_submission.py

.venv/bin/python evaluate.py \
  --architecture "$TASK_DIR/environment/inputs/architecture.json" \
  --candidate "$output/model.safetensors" --device cuda --batch-size 8 \
  > "$output/results.json"
```
