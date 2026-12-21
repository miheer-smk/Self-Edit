"""Aggregate the benchmark’s token-level measurements."""

import math


def score(samples, predict):
    results = {}
    for metric in ("wikitext", "tinystories"):
        sequences, byte_counts = zip(*samples[metric], strict=True)
        loss = sum(nll for nll, _ in predict(list(sequences)))
        results[metric] = {
            "bits_per_byte": loss / math.log(2) / sum(byte_counts),
            "texts": len(sequences),
        }

    blimp = samples["blimp"]
    flat = [sequence for group in blimp.values() for pair in group for sequence in pair]
    losses = iter(nll for nll, _ in predict(flat))
    pairs = sum(map(len, blimp.values()))
    correct = sum(next(losses) < next(losses) for _ in range(pairs))
    results["blimp"] = {
        "accuracy": correct / pairs,
        "correct": correct,
        "pairs": pairs,
        "groups": len(blimp),
    }

    lambada = samples["lambada"]
    decisions = predict([prefix + target for prefix, target in lambada])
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
