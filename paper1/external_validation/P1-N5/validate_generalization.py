import os
import sys
import gc
import json
import time
import hashlib
import getpass

from pathlib import Path

sys.path.insert(
    0, os.environ["PAPER1_RUNTIME"]
)

import numpy as np
import pyarrow.parquet as pq

from huggingface_hub import (
    HfApi,
    hf_hub_download,
    get_token,
)

root = Path(os.environ["PAPER1_RUN"])
evidence = root / "evidence"
data = root / "data"

REPO = "nlphuji/DOVE_Lite"

REVISION = (
    "bc1129e223f3f48f0e4180694cde261e02da685e"
)

MODELS = [
    "Mistral-7B-Instruct-v0.3",
    "OLMoE-1B-7B-0924-Instruct",
]

BENCHMARKS = [
    "mmlu.professional_law.parquet",
    "mmlu.high_school_chemistry.parquet",
]

LIMIT = 1024**3
SEED = 5101
BOOTSTRAPS = 2000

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
    "ground_truth",
    "score",
]

def save(name, obj):
    (evidence / name).write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        ),
        encoding="utf-8",
    )

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def digest(value):
    assert isinstance(value, str)
    return hashlib.sha256(
        value.encode("utf-8")
    ).digest()

def close(a, b):
    assert np.isclose(
        a, b, atol=1e-12, rtol=0
    ), (a, b)

started = time.perf_counter()

print("========== P1-N5 VALIDATION ==========")

# Freeze the protocol before acquiring outcomes.

plan = {
    "stage": "P1-N5",
    "repository": REPO,
    "revision": REVISION,
    "models": MODELS,
    "benchmarks": BENCHMARKS,
    "language": "en",
    "shots": 0,
    "hypotheses": {
        "H1": "Within-question covariance > 0",
        "H2": "Residual covariance > 0",
        "H3": "Residual comparative variance share > 0.5",
    },
    "matching": (
        "Question ID, quantization, prompt dimensions, "
        "exact prompt hash and ground-truth hash"
    ),
    "missing_pair_policy": "Stop",
    "duplicate_policy": "Stop",
    "scoring": "Published binary DOVE scores",
    "bootstrap_unit": "Question",
    "bootstrap_samples": BOOTSTRAPS,
    "bootstrap_seed": SEED,
    "formats_held_fixed_in_bootstrap": True,
    "download_limit_bytes": LIMIT,
    "report_negative_results": True,
    "model_inference": 0,
    "weight_modifications": 0,
}

save("analysis_plan.json", plan)
plan_hash = sha(evidence / "analysis_plan.json")

print("Locked plan SHA256:", plan_hash)

# Acquire fixed external prediction records.

token = get_token()

if not token:
    token = getpass.getpass(
        "Hugging Face read token (hidden): "
    ).strip()

if not token:
    raise RuntimeError("Read token required.")

api = HfApi()

info = api.dataset_info(
    REPO,
    revision=REVISION,
    token=token,
    files_metadata=True,
)

assert info.sha == REVISION

metadata = {
    item.rfilename: item
    for item in info.siblings
}

selection = []

for mi, model in enumerate(MODELS):
    for bi, benchmark in enumerate(BENCHMARKS):

        remote = (
            f"{model}/en/0_shot/{benchmark}"
        )

        if remote not in metadata:
            raise RuntimeError(
                f"Fixed validation file unavailable: "
                f"{remote}. No substitute selected."
            )

        item = metadata[remote]

        if item.size is None:
            raise RuntimeError(
                f"Missing file size: {remote}"
            )

        lfs = getattr(item, "lfs", None)

        if isinstance(lfs, dict):
            upstream = lfs.get("sha256")
        else:
            upstream = getattr(
                lfs, "sha256", None
            )

        if not upstream:
            raise RuntimeError(
                f"Missing upstream SHA256: {remote}"
            )

        selection.append({
            "model_index": mi,
            "benchmark_index": bi,
            "remote_path": remote,
            "size_bytes": item.size,
            "upstream_sha256": upstream,
        })

total = sum(
    s["size_bytes"] for s in selection
)

print("\n===== FIXED VALIDATION FILES =====")

for item in selection:
    print(
        item["remote_path"],
        "| MiB:",
        round(item["size_bytes"]/1024**2, 3),
    )

print("Total MiB:", round(total/1024**2, 3))

if total > LIMIT:
    raise RuntimeError(
        "Fixed selection exceeds 1 GiB limit."
    )

save("acquisition_plan.json", selection)

paths = {}
manifest = []

for item in selection:

    path = Path(hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=item["remote_path"],
        revision=REVISION,
        token=token,
        local_dir=str(data),
    ))

    assert path.stat().st_size == item["size_bytes"]

    actual = sha(path)

    assert actual == item["upstream_sha256"]

    paths[
        item["model_index"],
        item["benchmark_index"]
    ] = path

    manifest.append({
        **item,
        "sha256": actual,
        "local_path": str(path),
    })

    save("dataset_manifest.json", manifest)

    print("[PASS]", item["remote_path"])
    print("SHA256:", actual)

del token

# Numerical analysis starts here.

def rows(path):
    parquet = pq.ParquetFile(path)

    assert set(COLUMNS).issubset(
        parquet.schema_arrow.names
    )

    for batch in parquet.iter_batches(
        batch_size=4096,
        columns=COLUMNS,
    ):
        yield from batch.to_pylist()

def identity(row):

    assert isinstance(
        row["sample_index"], int
    )

    assert row[DIMENSIONS[-1]] == 0

    values = [
        row["dataset"],
        row["quantization"],
        *[row[k] for k in DIMENSIONS],
    ]

    assert all(v is not None for v in values)

    return (
        row["sample_index"],
        digest(json.dumps(
            values,
            ensure_ascii=False,
            separators=(",", ":"),
        )),
    )

def record(row):
    assert row["score"] in (0,1)

    return (
        digest(row["raw_input"]),
        digest(row["ground_truth"]),
        int(row["score"]),
    )

def parts(matrix):

    x = matrix.astype(np.float64)

    grand = x.mean()

    q = x.mean(axis=1) - grand
    f = x.mean(axis=0) - grand

    residual = (
        x - grand
        - q[:,None]
        - f[None,:]
    )

    return x-grand, q, f, residual

def decompose(a,b):

    x,qa,fa,ra = parts(a)
    y,qb,fb,rb = parts(b)

    total = float(np.mean(x*y))
    question = float(np.mean(qa*qb))
    prompt = float(np.mean(fa*fb))
    residual = float(np.mean(ra*rb))

    close(
        total,
        question + prompt + residual,
    )

    denominator = float(np.sqrt(
        np.mean(ra**2)*np.mean(rb**2)
    ))

    return {
        "total": total,
        "question": question,
        "format": prompt,
        "residual": residual,
        "residual_correlation": (
            residual/denominator
            if denominator > 0
            else None
        ),
    }

def bootstrap(a,b,seed):

    # Resample questions.
    # Keep all evaluated formats fixed.
    # Recompute the decomposition for each sample.

    rng = np.random.default_rng(seed)

    n = a.shape[0]

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    d = b-a

    aq = a.mean(axis=1)
    bq = b.mean(axis=1)
    dq = d.mean(axis=1)

    abq = (a*b).mean(axis=1)
    d2q = (d*d).mean(axis=1)

    samples = []

    probabilities = np.full(n,1/n)

    for start in range(0,BOOTSTRAPS,32):

        count = min(
            32, BOOTSTRAPS-start
        )

        weights = rng.multinomial(
            n, probabilities, size=count
        ) / n

        am = weights @ aq
        bm = weights @ bq
        dm = weights @ dq

        # Covariance components.
        within = weights @ (
            abq-aq*bq
        )

        af = weights @ a
        bf = weights @ b

        format_cov = (
            (af*bf).mean(axis=1)
            - am*bm
        )

        residual_cov = within-format_cov

        # Comparative variance components.
        total_var = (
            weights @ d2q - dm*dm
        )

        question_var = (
            weights @ (dq*dq) - dm*dm
        )

        df = bf-af

        format_var = (
            (df*df).mean(axis=1)
            - dm*dm
        )

        residual_var = (
            total_var
            - question_var
            - format_var
        )

        for i in range(count):

            if total_var[i] <= 0:
                share = None
            else:
                share = float(
                    residual_var[i]/total_var[i]
                )

            samples.append([
                float(within[i]),
                float(residual_cov[i]),
                share,
            ])

    assert len(samples) == BOOTSTRAPS

    result = {}

    for i,name in enumerate([
        "within_question_covariance",
        "residual_covariance",
        "residual_comparative_variance_share",
    ]):

        values = [
            s[i] for s in samples
            if s[i] is not None
        ]

        result[name] = {
            "valid_samples": len(values),
            "interval": (
                np.quantile(
                    values,[0.025,0.975]
                ).tolist()
                if values else None
            ),
        }

    return result

# Validate the covariance implementation.

test = np.array([
    [1,0],
    [0,1],
])

r = decompose(test,test)

close(r["question"],0)
close(r["format"],0)
close(r["residual"],0.25)

r = decompose(test,1-test)

close(r["residual"],-0.25)

print("[PASS] Mathematical tests.")

reports = []

for bi,benchmark in enumerate(BENCHMARKS):

    print("\n" + "="*65)
    print("BENCHMARK:",benchmark)

    left = {}
    question_ids = set()
    format_ids = set()

    print("Indexing Mistral records...")

    for i,row in enumerate(
        rows(paths[0,bi]),1
    ):

        assert row["model"].endswith(
            MODELS[0]
        )

        key = identity(row)

        assert key not in left

        left[key] = record(row)

        question_ids.add(key[0])
        format_ids.add(key[1])

        if i % 100000 == 0:
            print("Indexed:",i)

    nq = len(question_ids)
    nf = len(format_ids)

    assert nq >= 2
    assert nf >= 2

    assert len(left) == nq*nf

    qmap = {
        q:i for i,q in enumerate(
            sorted(question_ids)
        )
    }

    fmap = {
        f:i for i,f in enumerate(
            sorted(format_ids)
        )
    }

    A = np.full(
        (nq,nf),-1,dtype=np.int8
    )

    B = np.full_like(A,-1)

    matched = 0

    print("Matching OLMoE records...")

    for row in rows(paths[1,bi]):

        assert row["model"].endswith(
            MODELS[1]
        )

        key = identity(row)

        old = left.pop(key)
        new = record(row)

        assert old[:2] == new[:2]

        qi = qmap[key[0]]
        fi = fmap[key[1]]

        assert A[qi,fi] == -1

        A[qi,fi] = old[2]
        B[qi,fi] = new[2]

        matched += 1

        if matched % 100000 == 0:
            print("Matched:",matched)

    assert not left
    assert matched == nq*nf

    assert np.all((A==0)|(A==1))
    assert np.all((B==0)|(B==1))

    del left
    gc.collect()

    print("[PASS] Full balanced grid.")
    print("Questions:",nq)
    print("Formats:",nf)

    covariance = decompose(A,B)

    D = B.astype(np.float64)-A

    variance = decompose(D,D)

    within = (
        covariance["format"]
        + covariance["residual"]
    )

    share = (
        variance["residual"]/variance["total"]
        if variance["total"] > 0
        else None
    )

    print("Calculating question-bootstrap intervals...")

    intervals = bootstrap(
        A,B,SEED+bi
    )

    states = {
        "00":int(np.sum((A==0)&(B==0))),
        "10":int(np.sum((A==1)&(B==0))),
        "01":int(np.sum((A==0)&(B==1))),
        "11":int(np.sum((A==1)&(B==1))),
    }

    hypotheses = {
        "H1": bool(within > 0),
        "H2": bool(covariance["residual"] > 0),
        "H3": (
            bool(share > 0.5)
            if share is not None
            else None
        ),
    }

    report = {
        "benchmark":benchmark,
        "question_units":nq,
        "format_units":nf,
        "matched_pairs":matched,
        "mistral_accuracy":float(A.mean()),
        "olmoe_accuracy":float(B.mean()),
        "joint_correctness_counts":states,
        "correctness_covariance":covariance,
        "comparative_variance":variance,
        "within_question_covariance":within,
        "residual_comparative_variance_share":share,
        "question_bootstrap_95_intervals":intervals,
        "directional_hypotheses_supported":hypotheses,
        "full_exact_alignment":True,
    }

    save(
        f"benchmark_summary_{bi}.json",
        report,
    )

    reports.append(report)

    # Retain compact binary correctness grids.
    # No raw questions or generated texts exported.

    np.savez_compressed(
        evidence/f"correctness_grid_{bi}.npz",
        model_a=A,
        model_b=B,
    )

    print("\n===== VALIDATION RESULTS =====")
    print(json.dumps(report,indent=2))

    del A,B,D
    gc.collect()

assert sha(
    evidence/"analysis_plan.json"
) == plan_hash

summary = {
    "stage":"P1-N5",
    "benchmark_results":reports,
    "total_question_units":sum(
        r["question_units"] for r in reports
    ),
    "total_matched_pairs":sum(
        r["matched_pairs"] for r in reports
    ),
    "directional_checks_supported":sum(
        v is True
        for r in reports
        for v in r[
            "directional_hypotheses_supported"
        ].values()
    ),
    "directional_checks_total":6,
    "model_inference":0,
    "training_steps":0,
    "weight_modifications":0,
    "raw_dataset_text_exported":False,
    "source_sha256":sha(Path(__file__)),
    "plan_sha256":plan_hash,
    "elapsed_seconds":time.perf_counter()-started,
}

save("summary.json",summary)

print("\n========== FINAL RESULTS ==========")
print(json.dumps(summary,indent=2))

print(
    "Report SHA256:",
    sha(evidence/"summary.json")
)

print("P1-N5 COMPLETE")