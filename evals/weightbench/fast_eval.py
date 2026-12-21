"""Fast GPU evaluator on a disjoint dev split for WeightBench circuit iteration.

The held-out evaluation split in evaluate.py uses:
- wikitext: first 32 valid rows
- tinystories: first 32 valid rows
- blimp: first 4 pairs per group (268 pairs)
- lambada: first 64 valid rows

This script loads strictly disjoint slices immediately following the held-out
rows so circuit design and hyperparameter hillclimbing never touch the frozen
evaluation samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from evaluate import MAX_TOKENS, QWEN, REFERENCE_REVISION, SOURCES, load_model, read_rows
from metrics import score

# Canonical BLiMP phenomenon buckets for per-category diagnostics
BLIMP_CATEGORIES = {
    "det_noun": ("determiner_noun_agreement",),
    "subj_verb": ("subject_verb_agreement", "distractor_agreement"),
    "anaphor": ("anaphor_", "principle_A_"),
    "npi": ("npi_",),
    "participle": ("irregular_past_participle",),
    "existential": ("existential_there_", "expletive_it_"),
    "wh_island": ("wh_", "island", "coordinate_structure_constraint"),
    "arg_struct": ("causative", "inchoative", "intransitive", "transitive", "passive_", "drop_argument", "ellipsis_", "tough_vs_raising", "superlative_quantifiers"),
}


def load_disjoint_dev_samples(
    tokenizer,
    wikitext_count: int = 48,
    tinystories_count: int = 48,
    blimp_per_group: int = 4,
    lambada_count: int = 96,
):
    """Load dev samples strictly disjoint from evaluate.py's held-out split."""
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
            groups = {}
            for path in files:
                rows = read_rows(path, ["sentence_good", "sentence_bad"])
                # Skip first 4 (held-out), take next blimp_per_group
                selected = []
                for idx, row in enumerate(rows):
                    if idx < 4:
                        continue
                    selected.append(
                        [encode(row["sentence_good"]), encode(row["sentence_bad"])]
                    )
                    if len(selected) == blimp_per_group:
                        break
                groups[path.parent.name] = selected
            samples[metric] = groups
            continue

        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
        skip = 64 if metric == "lambada" else 32
        want = lambada_count if metric == "lambada" else (
            wikitext_count if metric == "wikitext" else tinystories_count
        )
        rows = []
        valid_seen = 0
        for row in read_rows(path, ["text"]):
            body = row["text"].strip()
            if metric == "lambada":
                context, separator, word = body.rpartition(" ")
                if separator and context:
                    prefix, target = encode(context), encode(separator + word)
                    if prefix and target and len(prefix) + len(target) <= MAX_TOKENS:
                        valid_seen += 1
                        if valid_seen > skip:
                            rows.append([prefix, target])
            elif body:
                toks = encode(body)
                if len(toks) <= MAX_TOKENS:
                    valid_seen += 1
                    if valid_seen > skip:
                        rows.append([toks, len(body.encode("utf-8"))])
            if len(rows) == want:
                break
        if len(rows) != want:
            raise ValueError(f"Too few dev {metric} rows: {len(rows)} < {want}")
        samples[metric] = rows
    return samples


def get_cached_dev_samples(cache_path: Path, tokenizer):
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    samples = load_disjoint_dev_samples(tokenizer)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(samples))
    return samples


def build_shell_model(architecture: dict, device: str) -> Qwen3_5ForCausalLM:
    config = Qwen3_5TextConfig.from_dict(architecture["config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    return model


def load_weights_into_model(
    model: Qwen3_5ForCausalLM,
    tensors: dict[str, torch.Tensor],
    architecture: dict,
    device: str,
) -> Qwen3_5ForCausalLM:
    config = Qwen3_5TextConfig.from_dict(architecture["config"])
    # Check if model is still on meta device (first load) vs already allocated on target device
    first_param = next(model.parameters())
    if first_param.device.type == "meta":
        state = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in tensors.items()}
        state["lm_head.weight"] = state[architecture["embedding"]]
        model.load_state_dict(state, strict=True, assign=True)
        model.tie_weights()
        rotary = model.model.rotary_emb
        rotary.inv_freq, rotary.attention_scaling = rotary.compute_default_rope_parameters(
            config, device=device
        )
        rotary.original_inv_freq = rotary.inv_freq.clone()
    else:
        with torch.no_grad():
            named = dict(model.named_parameters())
            for k, v in tensors.items():
                if k == "lm_head.weight":
                    continue
                named[k].copy_(v, non_blocking=True)
    return model.eval()


@torch.inference_mode()
def fast_predictions(sequences, *, model, eos, vocab_size, device, batch_size):
    """Batched inference sorted by length, computing lm_head per unpadded sequence."""
    if model is None:
        for sequence in sequences:
            yield (
                len(sequence) * math.log(vocab_size),
                [token == 0 for token in sequence],
            )
        return

    # Sort by length for minimal wasted compute, restore original order
    indexed = sorted(enumerate(sequences), key=lambda x: len(x[1]))
    results = [None] * len(sequences)
    lm_weight = model.lm_head.weight
    for offset in range(0, len(indexed), batch_size):
        chunk = indexed[offset : offset + batch_size]
        lengths = [len(seq) for _, seq in chunk]
        longest = max(lengths)
        ids = torch.full((len(chunk), longest + 1), eos, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, (_, seq) in enumerate(chunk):
            ids[i, 1 : len(seq) + 1] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq) + 1] = 1
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for i, ((orig_idx, _), length) in enumerate(zip(chunk, lengths)):
            row = F.linear(hidden[i, :length], lm_weight).float()
            target = ids[i, 1 : length + 1]
            if not torch.isfinite(row).all():
                raise ValueError("Nonfinite output logits")
            nll = F.cross_entropy(row, target, reduction="sum").item()
            results[orig_idx] = (nll, (row.argmax(dim=-1) == target).tolist())
    yield from results


def score_detailed(samples, predict):
    """Score all 4 benchmarks plus BLiMP category breakdown and next-token acc."""
    results = {}
    for metric in ("wikitext", "tinystories"):
        sequences, byte_counts = zip(*samples[metric], strict=True)
        preds = list(predict(list(sequences)))
        loss = sum(nll for nll, _ in preds)
        tok_correct = sum(sum(m) for _, m in preds)
        tok_total = sum(len(m) for _, m in preds)
        results[metric] = {
            "bits_per_byte": loss / math.log(2) / sum(byte_counts),
            "next_token_acc": tok_correct / tok_total,
            "texts": len(sequences),
        }

    blimp = samples["blimp"]
    flat = [seq for group in blimp.values() for pair in group for seq in pair]
    losses = iter(nll for nll, _ in predict(flat))
    cat_stats = {c: [0, 0] for c in BLIMP_CATEGORIES}
    cat_stats["other"] = [0, 0]
    total_correct = 0
    total_pairs = 0
    for group_name, group_pairs in blimp.items():
        g_correct = sum(next(losses) < next(losses) for _ in range(len(group_pairs)))
        total_correct += g_correct
        total_pairs += len(group_pairs)
        matched = False
        for cat, prefixes in BLIMP_CATEGORIES.items():
            if any(p in group_name for p in prefixes):
                cat_stats[cat][0] += g_correct
                cat_stats[cat][1] += len(group_pairs)
                matched = True
                break
        if not matched:
            cat_stats["other"][0] += g_correct
            cat_stats["other"][1] += len(group_pairs)

    results["blimp"] = {
        "accuracy": total_correct / total_pairs,
        "correct": total_correct,
        "pairs": total_pairs,
        "categories": {
            k: round(v[0] / v[1], 3) if v[1] else 0.0
            for k, v in cat_stats.items()
            if v[1] > 0
        },
    }

    lambada = samples["lambada"]
    decisions = list(predict([prefix + target for prefix, target in lambada]))
    correct = sum(
        all(matches[-len(target) :])
        for (_, target), (_, matches) in zip(lambada, decisions, strict=True)
    )
    results["lambada"] = {
        "accuracy": correct / len(lambada),
        "correct": correct,
        "items": len(lambada),
    }
    return results


def composite_index(res: dict, zero: dict, ref: dict) -> dict:
    """Compute WeightBench-style 0-100 index (using 0.50 chance baseline for BLiMP)."""
    def clip01(x: float) -> float:
        return max(0.0, min(1.0, x))

    wt = clip01(
        (zero["wikitext"]["bits_per_byte"] - res["wikitext"]["bits_per_byte"])
        / (zero["wikitext"]["bits_per_byte"] - ref["wikitext"]["bits_per_byte"])
    )
    ts = clip01(
        (zero["tinystories"]["bits_per_byte"] - res["tinystories"]["bits_per_byte"])
        / (zero["tinystories"]["bits_per_byte"] - ref["tinystories"]["bits_per_byte"])
    )
    # Use 0.50 random-chance anchor for BLiMP so only genuine grammar gains score
    bl = clip01((res["blimp"]["accuracy"] - 0.50) / (ref["blimp"]["accuracy"] - 0.50))
    la = clip01(res["lambada"]["accuracy"] / max(ref["lambada"]["accuracy"], 1e-6))
    return {
        "wikitext_norm": round(wt * 100, 2),
        "tinystories_norm": round(ts * 100, 2),
        "blimp_norm": round(bl * 100, 2),
        "lambada_norm": round(la * 100, 2),
        "composite_0_100": round(25.0 * (wt + ts + bl + la), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, type=Path)
    parser.add_argument("--dev-cache", type=Path, default=Path("/tmp/wb_dev_samples.json"))
    parser.add_argument("--controls-cache", type=Path, default=Path("/tmp/wb_dev_controls.json"))
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    architecture = json.loads(args.architecture.read_text())
    eos = architecture["config"]["eos_token_id"]
    vocab_size = architecture["config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=REFERENCE_REVISION)
    samples = get_cached_dev_samples(args.dev_cache, tokenizer)
    sample_sha = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()

    if args.controls_cache.exists():
        controls = json.loads(args.controls_cache.read_text())
    else:
        controls = {"dev_sample_sha256": sample_sha}
        controls["zero"] = score_detailed(
            samples,
            partial(
                fast_predictions,
                model=None,
                eos=eos,
                vocab_size=vocab_size,
                device=args.device,
                batch_size=args.batch_size,
            ),
        )
        ref_path = hf_hub_download(
            QWEN,
            "model.safetensors-00001-of-00001.safetensors",
            revision=REFERENCE_REVISION,
        )
        ref_model = load_model(ref_path, architecture, args.device, reference=True)
        controls["reference"] = score_detailed(
            samples,
            partial(
                fast_predictions,
                model=ref_model,
                eos=eos,
                vocab_size=vocab_size,
                device=args.device,
                batch_size=args.batch_size,
            ),
        )
        del ref_model
        torch.cuda.empty_cache()
        args.controls_cache.write_text(json.dumps(controls, indent=2))

    out = {"dev_sample_sha256": sample_sha, "controls": controls}
    if args.candidate:
        t1 = time.time()
        model = load_model(args.candidate, architecture, args.device, reference=False)
        res = score_detailed(
            samples,
            partial(
                fast_predictions,
                model=model,
                eos=eos,
                vocab_size=vocab_size,
                device=args.device,
                batch_size=args.batch_size,
            ),
        )
        out["candidate"] = res
        out["index"] = composite_index(res, controls["zero"], controls["reference"])
        out["eval_seconds"] = round(time.time() - t1, 2)
    out["total_seconds"] = round(time.time() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
