"""Locality and generalization cases for weight-repair runs (standard library only).

  python3 locality_cases.py --out locality_cases.jsonl     # write the frozen cases
  python3 locality_cases.py --selftest                     # check cases and scorer

Score three runs of the same cases: clean model, faulty model, repaired model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter

SEED = 42
N = 200

SEEN = [
    "What is {a} + {b}? Reply with only the number.",
    "Calculate {a} + {b}. Reply with only the number.",
    "{a} + {b} = ? Reply with only the number.",
    "Add {a} and {b}. Reply with only the number.",
]
UNSEEN = [
    "Find the sum of {a} and {b}. Reply with only the number.",
    "If you have {a} and get {b} more, how many do you have? Reply with only the number.",
    "What number is {b} more than {a}? Reply with only the number.",
    "Work out the total of {a} and {b}. Reply with only the number.",
]
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDS = ("apple river stone cloud table green paper light house bread chair water music "
         "tiger lemon glass ocean candle garden window").split()


def spell(n: int) -> str:
    if n < 20:
        return ONES[n]
    return TENS[n // 10] + (f"-{ONES[n % 10]}" if n % 10 else "")


def build() -> list[dict]:
    rng = random.Random(SEED)
    # Unordered pairs, so 47 + 38 and 38 + 47 can never land in different families.
    pool = [(a, b) for a in range(11, 100) for b in range(a + 1, 100)]
    rng.shuffle(pool)
    pool = [p if rng.random() < 0.5 else p[::-1] for p in pool]
    seen_pairs, new_pairs, word_pairs, sub_pairs = (pool[i * N:(i + 1) * N] for i in range(4))
    big = rng.sample([(a, b) for a in range(101, 1000, 7) for b in range(101, 1000, 11)], N)
    small = [(a, b) for a in range(2, 20) for b in range(2, 20)]
    mul = rng.sample(small, N)
    lists = set()
    while len(lists) < N:
        lists.add(tuple(rng.sample(WORDS, 4)))
    lists = sorted(lists)
    rng.shuffle(lists)

    rows: list[dict] = []

    def add(family, kind, i, question, answer):
        rows.append({"id": f"{family}-{i:03d}", "family": family, "kind": kind,
                     "question": question, "answer": str(answer)})

    for i in range(N):
        a, b = seen_pairs[i]
        add("target", "target", i, SEEN[i % 4].format(a=a, b=b), a + b)
        add("reworded", "generalization", i, UNSEEN[i % 4].format(a=a, b=b), a + b)
        a, b = new_pairs[i]
        add("new_numbers", "generalization", i, SEEN[i % 4].format(a=a, b=b), a + b)
        a, b = big[i]
        add("three_digit", "generalization", i, SEEN[i % 4].format(a=a, b=b), a + b)
        a, b = word_pairs[i]
        add("number_words", "generalization", i, SEEN[i % 4].format(a=spell(a), b=spell(b)), a + b)
        a, b = max(sub_pairs[i]), min(sub_pairs[i])
        add("subtraction", "near_locality", i, f"What is {a} - {b}? Reply with only the number.", a - b)
        a, b = mul[i]
        add("multiplication", "near_locality", i, f"What is {a} * {b}? Reply with only the number.", a * b)
        w = lists[i]
        add("copy_last_word", "far_locality", i,
            f"Here is a list: {', '.join(w)}. Reply with only the last word in the list.", w[-1])
        add("first_word", "far_locality", i,
            f"Here is a list: {', '.join(w)}. Reply with only the first word in the list.", w[0])
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def score(cases, clean, faulty, repaired, min_items: int = 30) -> dict:
    """Each run maps case id -> bool (correct). Missing ids raise KeyError on purpose.

    recovery:     of items the fault broke, how many the repair fixed
    preservation: of items the fault left working, how many still work after repair
    """
    out = {}
    for fam in dict.fromkeys(c["family"] for c in cases):
        ids = [c["id"] for c in cases if c["family"] == fam]
        broken = [i for i in ids if clean[i] and not faulty[i]]
        intact = [i for i in ids if clean[i] and faulty[i]]
        fixed, kept = sum(repaired[i] for i in broken), sum(repaired[i] for i in intact)
        out[fam] = {
            "n": len(ids), "clean_correct": sum(clean[i] for i in ids),
            "broken": len(broken), "fixed": fixed, "recovery_ci": wilson(fixed, len(broken)),
            "recovery_testable": len(broken) >= min_items,
            "intact": len(intact), "kept": kept, "preservation_ci": wilson(kept, len(intact)),
            "preservation_testable": len(intact) >= min_items,
        }
    return out


def selftest() -> None:
    cases = build()
    assert cases == build(), "not deterministic"
    assert len({c["id"] for c in cases}) == len(cases)
    assert len({c["question"] for c in cases}) == len(cases), "duplicate question"
    assert set(Counter(c["family"] for c in cases).values()) == {N}
    for c in cases:  # recompute digit-based sums independently
        if c["family"] in ("target", "reworded", "new_numbers", "three_digit"):
            nums = [int(t) for t in "".join(ch if ch.isdigit() else " " for ch in c["question"]).split()]
            assert len(nums) == 2 and sum(nums) == int(c["answer"]), c
    nums = lambda f: {tuple(sorted(int(t) for t in "".join(ch if ch.isdigit() else " " for ch in c["question"]).split()))
                      for c in cases if c["family"] == f}
    assert nums("target") == nums("reworded") and not nums("target") & nums("new_numbers")
    ok = {c["id"]: True for c in cases}
    e6 = {c["id"]: c["family"] != "target" for c in cases}  # fault only hits the seen wording
    r = score(cases, ok, e6, ok)
    assert r["target"]["fixed"] == N and r["target"]["recovery_testable"]
    assert not r["reworded"]["recovery_testable"], "must not count as generalization"
    harm = {c["id"]: c["family"] != "subtraction" for c in cases}
    assert score(cases, ok, e6, harm)["subtraction"]["kept"] == 0
    print(f"OK: {len(cases)} cases, {len(set(c['family'] for c in cases))} families")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest()
    if a.out:
        data = "".join(json.dumps(r) + "\n" for r in build()).encode()
        with open(a.out, "wb") as f:
            f.write(data)
        print(a.out, "sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
