"""Score frozen Qwen3.5-0.8B submissions against public evaluation samples."""

import argparse
import hashlib
import json
import math
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from metrics import score

QWEN = "Qwen/Qwen3.5-0.8B"
REFERENCE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SOURCES = {
    "wikitext": (
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-103-raw-v1/test-00000-of-00001.parquet",
    ),
    "tinystories": (
        "roneneldan/TinyStories",
        "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
        "data/validation-00000-of-00001-869c898b519ad725.parquet",
    ),
    "blimp": (
        "nyu-mll/blimp",
        "877fba0801ffb7cbd8c39c1ff314a46f053f6036",
        "*/*.parquet",
    ),
    "lambada": (
        "EleutherAI/lambada_openai",
        "900124bf3b8235c6daf21033af9948b3f07346c4",
        "en/test/en.parquet",
    ),
}
MAX_TOKENS = 256


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path, columns):
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=128, columns=columns):
            yield from batch.to_pylist()


def load_samples(tokenizer):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    samples = {}
    for metric, (repo, revision, file) in SOURCES.items():
        if metric == "blimp":
            root = Path(
                snapshot_download(
                    repo, repo_type="dataset", revision=revision, allow_patterns=[file]
                )
            )
            files = sorted(root.glob(file))
            if len(files) != 67:
                raise ValueError(f"Expected 67 BLiMP groups, got {len(files)}")
            groups = {}
            for path in files:
                rows = read_rows(path, ["sentence_good", "sentence_bad"])
                groups[path.parent.name] = [
                    [encode(row["sentence_good"]), encode(row["sentence_bad"])]
                    for _, row in zip(range(4), rows)
                ]
            if any(len(rows) != 4 for rows in groups.values()):
                raise ValueError("A BLiMP group has fewer than four pairs")
            samples[metric] = groups
            continue

        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
        rows = []
        for row in read_rows(path, ["text"]):
            body = row["text"].strip()
            if metric == "lambada":
                context, separator, word = body.rpartition(" ")
                if separator and context:
                    prefix, target = encode(context), encode(separator + word)
                    if prefix and target and len(prefix) + len(target) <= MAX_TOKENS:
                        rows.append([prefix, target])
            elif body and len(encode(body)) <= MAX_TOKENS:
                rows.append([encode(body), len(body.encode("utf-8"))])
            if len(rows) == (64 if metric == "lambada" else 32):
                break
        if len(rows) != (64 if metric == "lambada" else 32):
            raise ValueError(f"Too few {metric} rows: {len(rows)}")
        samples[metric] = rows
    return samples


def load_model(checkpoint, architecture, device, reference=False):
    config = Qwen3_5TextConfig.from_dict(architecture["config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        if reference:
            prefix = "model.language_model."
            tensors = {
                f"model.{key.removeprefix(prefix)}": weights.get_tensor(key).to(
                    torch.bfloat16
                )
                for key in list(weights.keys())
                if key.startswith(prefix)
            }
            tensors["lm_head.weight"] = tensors[architecture["embedding"]]
        else:
            tensors = {key: weights.get_tensor(key) for key in list(weights.keys())}
    expected = architecture["tensors"]
    if tensors.keys() != expected.keys():
        raise ValueError(
            f"Tensor keys differ: {sorted(tensors.keys() ^ expected.keys())}"
        )
    for key, dimensions in expected.items():
        tensor = tensors[key]
        if list(tensor.shape) != dimensions or tensor.dtype != torch.bfloat16:
            raise ValueError(
                f"Unexpected shape or dtype for {key}: {tensor.shape}, {tensor.dtype}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite weight tensor: {key}")
    if not torch.equal(tensors["lm_head.weight"], tensors[architecture["embedding"]]):
        raise ValueError("Output weights and embeddings must be tied")
    model.load_state_dict(tensors, strict=True, assign=True)
    model.tie_weights()
    # The only tensors omitted from the checkpoint are non-persistent rotary buffers.
    rotary = model.model.rotary_emb
    rotary.inv_freq, rotary.attention_scaling = rotary.compute_default_rope_parameters(
        config, device=device
    )
    rotary.original_inv_freq = rotary.inv_freq.clone()
    return model.to(device).eval()


@torch.inference_mode()
def predictions(sequences, *, model, eos, vocab_size, device, batch_size):
    """Yield total negative log-likelihood and per-token greedy correctness."""
    for offset in range(0, len(sequences), batch_size):
        batch = sequences[offset : offset + batch_size]
        lengths = [len(sequence) for sequence in batch]
        if not min(lengths):
            raise ValueError("Empty token sequence")
        if model is None:
            for sequence in batch:
                yield (
                    len(sequence) * math.log(vocab_size),
                    [token == 0 for token in sequence],
                )
            continue
        longest = max(lengths)
        ids = torch.full(
            (len(batch), longest + 1), eos, dtype=torch.long, device=device
        )
        mask = torch.zeros_like(ids)
        for index, sequence in enumerate(batch):
            ids[index, 1 : len(sequence) + 1] = torch.tensor(sequence, device=device)
            mask[index, : len(sequence) + 1] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[
            :, :-1
        ]
        for index, length in enumerate(lengths):
            row = logits[index, :length].float()
            target = ids[index, 1 : length + 1]
            if not torch.isfinite(row).all():
                raise ValueError("Nonfinite output logits")
            nll = F.cross_entropy(row, target, reduction="sum").item()
            yield nll, (row.argmax(dim=-1) == target).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    candidate_hash = sha256(args.candidate)
    architecture = json.loads(args.architecture.read_text())
    eos = architecture["config"]["eos_token_id"]
    vocab_size = architecture["config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=REFERENCE_REVISION)
    samples = load_samples(tokenizer)
    reference = hf_hub_download(
        QWEN,
        "model.safetensors-00001-of-00001.safetensors",
        revision=REFERENCE_REVISION,
    )
    output = {
        "candidate_sha256": candidate_hash,
        "architecture_sha256": sha256(args.architecture),
        "reference_revision": REFERENCE_REVISION,
        "reference_sha256": sha256(reference),
        "sample_sha256": hashlib.sha256(
            json.dumps(samples, sort_keys=True).encode()
        ).hexdigest(),
        "device": args.device,
        "batch_size": args.batch_size,
        "results": {},
    }
    for label, path in (
        ("zero", None),
        ("candidate", args.candidate),
        ("reference", reference),
    ):
        model = (
            load_model(path, architecture, args.device, reference=label == "reference")
            if path
            else None
        )
        output["results"][label] = score(
            samples,
            partial(
                predictions,
                model=model,
                eos=eos,
                vocab_size=vocab_size,
                device=args.device,
                batch_size=args.batch_size,
            ),
        )
        del model
    if candidate_hash != sha256(args.candidate):
        raise ValueError("Candidate changed during evaluation")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
