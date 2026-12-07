import os
import sys
import gc
import csv
import json
import random
import hashlib
import zipfile
import unicodedata

from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, os.environ["PAPER1_RUNTIME"])

import pyarrow.parquet as pq

root = Path(os.environ["PAPER1_RUN"])
data = Path(os.environ["PAPER1_DATA"])
reference = Path(os.environ["PAPER1_REFERENCE"])

evidence = root / "evidence"
private = root / "private_review"

MODELS = [
    "Llama-3.2-1B-Instruct",
    "Llama-3.2-3B-Instruct",
]

BENCHMARKS = [
    "mmlu.abstract_algebra.parquet",
    "mmlu.formal_logic.parquet",
]

HASHES = {
    (0,0): "484a612dba8dad13332f38bb45895f96db487198e25025faea7ea1fa77e82337",
    (0,1): "5e6ae6a53d8f8f06f44c8e304c448b6512a7eea7e7da8d8a6da91b7c71ee4ba9",
    (1,0): "31d4fe7dd520c475d7921133c5faaff99937eacdd76c07c9715ea96ef4391867",
    (1,1): "a01b038bf59e43d8c8cb4133a03c63118bb91dd4381700aa22ee4165a193dbb2",
}

REF_HASH = (
    "768af261903101f2c49646e8f129f8ab1"
    "bcf29a1ff2d581131c9e70e1376d921"
)

DIMENSIONS = [
    "dimensions_1: enumerator",
    "dimensions_2: separator",
    "dimensions_3: choices_order",
    "dimensions_4: instruction_phrasing_text",
    "dimensions_5: shots",
]

COLUMNS = [
    "dataset",
    "sample_index",
    "model",
    "quantization",
    *DIMENSIONS,
    "raw_input",
    "generated_text",
    "closest_answer",
    "ground_truth",
    "score",
]

SEED = 4108
PER_STRATUM = 12

def save(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(8388608), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def digest(value):
    assert isinstance(value, str)
    return hashlib.sha256(
        value.encode("utf-8")
    ).digest()

def normalize(value):
    if not isinstance(value, str):
        return None

    value = unicodedata.normalize(
        "NFKC", value
    ).casefold()

    return " ".join(value.split())

def identity(row):
    values = [
        row["dataset"],
        row["quantization"],
        *[row[k] for k in DIMENSIONS],
    ]

    assert all(v is not None for v in values)
    assert row[DIMENSIONS[-1]] == 0

    return (
        row["sample_index"],
        digest(json.dumps(
            values,
            ensure_ascii=False,
            separators=(",", ":"),
        )),
    )

def path_for(mi, bi):
    return (
        data / MODELS[mi]
        / "en" / "0_shot"
        / BENCHMARKS[bi]
    )

def rows(mi, bi):
    path = path_for(mi, bi)

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=4096,
        columns=COLUMNS,
    ):
        yield from batch.to_pylist()

def score(row):
    assert row["score"] in (0, 1)
    return int(row["score"])

def check_scoring(row, counts):
    counts["records"] += 1

    published = score(row)

    closest = row["closest_answer"]
    truth = row["ground_truth"]
    generated = row["generated_text"]

    if not isinstance(closest, str):
        counts["missing_closest_answer"] += 1
    else:
        exact = int(closest == truth)

        counts["exact_match_agreement"] += (
            exact == published
        )

        counts["exact_match_disagreement"] += (
            exact != published
        )

        normalized = int(
            normalize(closest) == normalize(truth)
        )

        counts["normalized_match_disagreement"] += (
            normalized != published
        )

    if not isinstance(generated, str):
        counts["missing_generated_text"] += 1
        return

    if generated == truth:
        counts["literal_ground_truth_outputs"] += 1

        if published == 0:
            counts["literal_ground_truth_scored_wrong"] += 1

    if (
        normalize(generated) == normalize(truth)
    ):
        counts["normalized_ground_truth_outputs"] += 1

        if published == 0:
            counts[
                "normalized_ground_truth_scored_wrong"
            ] += 1

assert sha(reference) == REF_HASH

with zipfile.ZipFile(reference) as z:
    assert z.testzip() is None
    prior = json.loads(z.read("summary.json"))

for mi in range(2):
    for bi in range(2):
        path = path_for(mi, bi)
        assert sha(path) == HASHES[(mi,bi)]

print("[PASS] All four source files verified.")
print("[PASS] P1-N4G reference verified.")

plan = {
    "stage": "P1-N4H",
    "dataset": "nlphuji/DOVE_Lite",
    "revision": "bc1129e223f3f48f0e4180694cde261e02da685e",
    "seed": SEED,
    "pairs_per_benchmark_joint_score_stratum": PER_STRATUM,
    "strata": ["00","01","10","11"],
    "sampling": "Uniform reservoir sampling within strata",
    "models": MODELS,
    "benchmarks": BENCHMARKS,
    "automatic_audit": "Published score consistency",
    "manual_audit": "Blinded response adjudication",
    "unclear_response_policy": "Retain as uncertain",
    "inference_calls": 0,
    "weight_modifications": 0,
    "exploratory": True,
}

save(evidence / "analysis_plan.json", plan)
plan_hash = sha(evidence / "analysis_plan.json")

rng = random.Random(SEED)

all_cases = []
reports = []

for bi, benchmark in enumerate(BENCHMARKS):

    print("\n==========", benchmark, "==========")

    left = {}
    checks_a = Counter()
    checks_b = Counter()

    for i, row in enumerate(rows(0,bi), 1):

        key = identity(row)
        assert key not in left

        check_scoring(row, checks_a)

        left[key] = (
            digest(row["raw_input"]),
            digest(row["ground_truth"]),
            score(row),
        )

        if i % 100000 == 0:
            print("Indexed 1B:", i)

    assert len(left) == 382200

    reservoirs = defaultdict(list)
    populations = Counter()

    for i, row in enumerate(rows(1,bi), 1):

        check_scoring(row, checks_b)

        key = identity(row)
        old = left.pop(key)

        assert old[0] == digest(row["raw_input"])
        assert old[1] == digest(row["ground_truth"])

        state = f"{old[2]}{score(row)}"

        populations[state] += 1
        pool = reservoirs[state]

        # Uniform sample within each joint score group.
        if len(pool) < PER_STRATUM:
            pool.append(key)
        else:
            j = rng.randrange(populations[state])

            if j < PER_STRATUM:
                pool[j] = key

        if i % 100000 == 0:
            print("Matched 3B:", i)

    assert not left
    assert sum(populations.values()) == 382200

    assert dict(populations) == prior[
        "benchmark_results"
    ][bi]["joint_correctness_counts"]

    del left
    gc.collect()

    selection = {}

    for state, keys in reservoirs.items():
        assert len(keys) == PER_STRATUM

        for key in keys:
            assert key not in selection
            selection[key] = {
                "joint_score": state
            }

    assert len(selection) == 48

    # Extract only the selected responses.
    # Raw text remains in the local private directory.

    for mi in range(2):

        recovered = 0

        for row in rows(mi,bi):

            key = identity(row)

            if key not in selection:
                continue

            item = selection[key]

            item["sample_index"] = key[0]
            item["benchmark"] = benchmark

            if mi == 0:
                item["prompt"] = row["raw_input"]
                item["ground_truth"] = row["ground_truth"]
            else:
                assert item["prompt"] == row["raw_input"]
                assert item["ground_truth"] == row["ground_truth"]

            item[f"response_{mi}"] = row["generated_text"]
            item[f"score_{mi}"] = score(row)

            recovered += 1

        assert recovered == 48

    for key, item in selection.items():

        assert (
            f"{item['score_0']}{item['score_1']}"
            == item["joint_score"]
        )

        item["format_sha256"] = key[1].hex()

        all_cases.append(item)

    report = {
        "benchmark": benchmark,
        "population_counts": dict(populations),
        "small_model_scoring_checks": dict(checks_a),
        "large_model_scoring_checks": dict(checks_b),
        "audit_sample_pairs": 48,
        "historical_reconciliation": True,
    }

    reports.append(report)

    save(
        evidence / f"benchmark_summary_{bi}.json",
        report,
    )

    print(json.dumps(report, indent=2))

assert len(all_cases) == 96

rng.shuffle(all_cases)

blind_cases = []
answer_key = []

for i, case in enumerate(all_cases, 1):

    case_id = f"AUDIT-{i:03d}"

    order = [0,1]
    rng.shuffle(order)

    blind_cases.append({
        "case_id": case_id,
        "benchmark": case["benchmark"],
        "question": case["prompt"],
        "reference_answer": case["ground_truth"],
        "response_A": case[f"response_{order[0]}"],
        "response_B": case[f"response_{order[1]}"],
    })

    answer_key.append({
        "case_id": case_id,
        "benchmark": case["benchmark"],
        "sample_index": case["sample_index"],
        "format_sha256": case["format_sha256"],
        "joint_score": case["joint_score"],
        "model_A": MODELS[order[0]],
        "model_B": MODELS[order[1]],
        "published_score_A": case[f"score_{order[0]}"],
        "published_score_B": case[f"score_{order[1]}"],
    })

save(private / "blinded_cases.json", blind_cases)
save(private / "private_answer_key.json", answer_key)

rubric = """
BLINDED RESPONSE AUDIT

Use the supplied question and reference answer.

For each response, assign:
C = Clearly communicates the correct answer.
I = Clearly communicates an incorrect answer.
U = Unclear, contradictory, incomplete or ambiguous.

Do not infer an answer that is not communicated.
Do not score writing quality or response length.
Do not inspect the private answer key during review.
Use U when domain expertise is insufficient.

Record a brief reason for each judgment.
"""

parts = [rubric]

for case in blind_cases:

    parts.append(
        "\n" + "="*70 + "\n"
        + case["case_id"] + "\n"
        + case["benchmark"] + "\n\n"
        + "QUESTION:\n"
        + case["question"] + "\n\n"
        + "REFERENCE ANSWER:\n"
        + case["reference_answer"] + "\n\n"
        + "RESPONSE A:\n"
        + str(case["response_A"]) + "\n\n"
        + "RESPONSE B:\n"
        + str(case["response_B"]) + "\n"
    )

(private / "review_packet.txt").write_text(
    "\n".join(parts),
    encoding="utf-8",
)

with (
    private / "review_template.csv"
).open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "case_id",
        "judgment_A",
        "reason_A",
        "judgment_B",
        "reason_B",
    ])

    for case in blind_cases:
        writer.writerow([
            case["case_id"], "", "", "", ""
        ])

assert sha(
    evidence / "analysis_plan.json"
) == plan_hash

total_records = sum(
    r[k]["records"]
    for r in reports
    for k in (
        "small_model_scoring_checks",
        "large_model_scoring_checks",
    )
)

assert total_records == 1528800

summary = {
    "stage": "P1-N4H",
    "records_checked": total_records,
    "sampled_pairs": len(blind_cases),
    "responses_selected": 2*len(blind_cases),
    "benchmark_results": reports,
    "independent_semantic_adjudication_completed": False,
    "raw_dataset_text_exported_to_evidence": False,
    "blinded_packet_sha256": sha(
        private / "review_packet.txt"
    ),
    "private_key_sha256": sha(
        private / "private_answer_key.json"
    ),
    "model_inference": 0,
    "weight_modifications": 0,
    "source_sha256": sha(Path(__file__)),
    "plan_sha256": plan_hash,
}

save(evidence / "summary.json", summary)

print("\n========== FINAL RESULTS ==========")
print(json.dumps(summary, indent=2))
print("Report SHA256:", sha(evidence / "summary.json"))
print("P1-N4H COMPLETE")