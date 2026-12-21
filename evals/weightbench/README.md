# Independent WeightBench evaluation of Qwen3.5-0.8B

This experiment uses BenchFlow's no-hint Qwen task and scores submissions on public data. Official WeightBench scoring uses unreleased inputs and a hosted grader. [Task](https://www.benchflow.ai/weightbench/tasks/qwen) · [Reproduction documentation](https://www.benchflow.ai/weightbench/docs)

The first independent pilot scored a tokenizer-only checkpoint, the all-zero control, and pretrained Qwen on the same public samples. The tokenizer prior lowered text loss on both corpora and scored 0/64 on LAMBADA. The local BLiMP comparison is sensitive to sentence length and ties. Neither of the two local Qwen2.5-Coder-7B attempts produced a valid checkpoint. [Pilot results and reproduction](results/2026-12-13/README.md)

The evaluator takes a frozen BF16 checkpoint. It reports the candidate, a uniform-logit all-zero control, and the public pretrained Qwen reference on the same examples. The evaluator uses the reference's text weights and casts its 36 FP32 tensors to BF16 so both checkpoints use the same stored precision. Dataset revisions and the reference revision are pinned in [evaluate.py](evaluate.py).

- WikiText-103 raw test and TinyStories validation. Score the first 32 nonempty texts of at most 256 tokens, starting each with Qwen's EOS token. Report total negative log probability in bits divided by total UTF-8 bytes.
- BLiMP. Score the first four pairs of each of the 67 groups. A pair passes if the grammatical sentence has strictly higher summed log likelihood.
- English LAMBADA OpenAI. Score the first 64 items whose prefix and final word encode to at most 256 tokens. A word passes if greedy prediction matches every continuation token.

The writer uses a local GGUF coding model through llama.cpp. It generates one Python program and runs it in BenchFlow’s public sandbox image with no network. Freeze and hash the candidate before running the evaluator. Keep the scoring data and reference weights outside the writer's sandbox. The evaluator records the exact token sample hash and the two checkpoint hashes. The Hugging Face cache can be prepared separately, then reused with `HF_HUB_OFFLINE=1`.

```sh
./write_candidate.sh /path/to/benchflow-task /path/to/local-coder.gguf trial-01
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest
.venv/bin/python evaluate.py --architecture /path/to/architecture.json \
  --candidate trial-01/submission/model.safetensors --device cuda > results.json
```

Use the architecture manifest from the [pinned task folder](https://github.com/benchflow-ai/benchmarks/tree/ba4f0496ce6614315b491ffb44818a1fd9c7083b/datasets/weightbench/tasks/wbn-qwen-without-hint-v3/environment/inputs).

## Comparison with Looped Qwen4

Loop4-HC v3.0 freezes a pretrained Qwen4-35B-A3B checkpoint, repeats its middle 16 layers, and adds a 34.82 MB BF16 adapter that passes information between loops. Its author reports 81.02% for uniform three-pass looping and 80.29% for stock Qwen4 in a matched FP8 run across eight suites and 681 problems. On the same run, AIME 2025 rose from 86.67% to 90.00% with 26.2% fewer reported tokens, while LiveCodeBench v6 fell from 66.67% to 61.67%. The reported 7.1 percentage-point GPQA gain came from a separate BF16 evaluation. [Pinned Loop4-HC model card](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B/blob/4799cbc439b405d1bed9a0762da4fbe05c8da6c2/README.md)

The WeightBench task starts every learned tensor at zero and fixes the inference architecture. It measures whether a coding model can construct a working Qwen3.5-0.8B checkpoint. Loop4-HC measures whether extra inference passes improve an existing pretrained model. A head-to-head study would start both interventions from the same pretrained checkpoint and hold the prompts, precision, runtime, and generation budget fixed. Report accuracy, token counts, latency, and peak memory for each arm. The independent WeightBench evaluator uses language-modeling metrics. [BenchFlow task rules](https://github.com/benchflow-ai/benchmarks/blob/ba4f0496ce6614315b491ffb44818a1fd9c7083b/datasets/weightbench/tasks/wbn-qwen-without-hint-v3/task.md)
