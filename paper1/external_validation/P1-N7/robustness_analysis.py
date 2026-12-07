import os
import sys
import io
import json
import time
import hashlib
import zipfile
from pathlib import Path

sys.path.insert(0, os.environ["PAPER1_RUNTIME"])

import numpy as np
import pyarrow
import pyarrow.parquet as pq

root = Path(os.environ["P1_N7_RUN"])
n5 = Path(os.environ["P1_N5_ARCHIVE"])
n6 = Path(os.environ["P1_N6_ARCHIVE"])

SEED = 7101
N = 999
ALPHA = 0.05
TOL = 1e-8

DIMENSIONS = [
    "dimensions_1: enumerator",
    "dimensions_2: separator",
    "dimensions_3: choices_order",
    "dimensions_4: instruction_phrasing_text",
    "dimensions_5: shots",
]

FIELDS = ["dataset", "quantization", *DIMENSIONS]

COLUMNS = [
    "sample_index",
    "model",
    "score",
    *FIELDS,
]

MODELS = [
    "Mistral-7B-Instruct-v0.3",
    "OLMoE-1B-7B-0924-Instruct",
]

BENCHMARKS = [
    "professional_law",
    "high_school_chemistry",
]

started = time.perf_counter()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (root / name).write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )

require(
    sha(n5) ==
    "2a0157435d31f9fc8c0b144a1e026e2a895f83296da439a6eceb9f1eb3f08c01",
    "P1-N5 input mismatch",
)

require(
    sha(n6) ==
    "6b37e99b4f3cdf49ee30020ed10dcc54b9067285d7c034417641b314b11c5905",
    "P1-N6 input mismatch",
)

# Freeze the protocol before configuration-family
# and profile-permutation analyses.

plan = {
    "stage": "P1-N7",
    "protected_inputs": {
        "P1-N5": sha(n5),
        "P1-N6": sha(n6),
    },
    "benchmarks": BENCHMARKS,
    "data_policy": (
        "Existing local Parquet files only. "
        "No substitutions or downloads."
    ),
    "metadata_reconstruction": (
        "Original P1-N5 identity hashing and sorting. "
        "Reconstructed scores must equal archived grids."
    ),
    "question_analysis": {
        "leave_one_question_out": True,
        "remove_top_10_residual_contributors": True,
        "status": (
            "Exploratory stress tests already previewed "
            "by the research coordinator."
        ),
    },
    "configuration_analysis": {
        "factors": FIELDS[1:],
        "within_each_level": True,
        "leave_one_level_out": True,
        "minimum_configurations": 2,
        "inference": "Descriptive sensitivity analysis",
    },
    "analytic_R2_reference": (
        "Covariance of projected fitted probability "
        "matrices. Reuse the full-grid probability fit "
        "when restricting to subsets."
    ),
    "profile_permutation": {
        "statistic": (
            "Mean product of two-way-centered "
            "logistic residual matrices."
        ),
        "strata": (
            "Joint model-specific question accuracies "
            "in four fixed equal-width bins per model."
        ),
        "bin_edges": [0, 0.25, 0.5, 0.75, 1],
        "permutation": (
            "Whole model-B residual question vectors "
            "permuted within joint strata; model A fixed."
        ),
        "replicates": N,
        "seed": SEED,
        "tail": "upper",
        "multiplicity": "Holm across two benchmarks",
        "alpha": ALPHA,
        "interpretation": (
            "Conditional sensitivity diagnostic. "
            "Approximate within-stratum exchangeability "
            "is assumed, not established."
        ),
    },
    "logistic_margin_tolerance": TOL,
    "logistic_max_iterations": 300,
    "report_all_results": True,
    "model_inference": 0,
    "training_steps": 0,
    "weight_modifications": 0,
    "new_downloads": 0,
}

save("analysis_plan.json", plan)
plan_hash = sha(root / "analysis_plan.json")

print("Locked protocol SHA256:", plan_hash, flush=True)

# Mathematical utilities.

def residual(x):
    x = np.asarray(x, dtype=np.float64)

    return (
        x
        - x.mean(axis=1, keepdims=True)
        - x.mean(axis=0, keepdims=True)
        + x.mean()
    )

def covariance(a, b):
    return float(np.mean(residual(a) * residual(b)))

def sigmoid(z):
    return 1.0 / (
        1.0 + np.exp(-np.clip(z, -40, 40))
    )

def fit_logistic(x):

    r = x.mean(axis=1)
    c = x.mean(axis=0)

    require(
        np.all((r > 0) & (r < 1))
        and np.all((c > 0) & (c < 1)),
        "Boundary margins in additive fit",
    )

    u = np.log(r / (1-r))
    v = np.zeros(c.size)

    for iteration in range(1, 301):

        p = sigmoid(u[:, None] + v[None, :])

        den = np.maximum(
            (p*(1-p)).mean(axis=1), 1e-12
        )

        u += np.clip(
            (r-p.mean(axis=1))/den, -2, 2
        )

        p = sigmoid(u[:, None] + v[None, :])

        den = np.maximum(
            (p*(1-p)).mean(axis=0), 1e-12
        )

        v += np.clip(
            (c-p.mean(axis=0))/den, -2, 2
        )

        shift = v.mean()
        v -= shift
        u += shift

        p = sigmoid(u[:, None] + v[None, :])

        error = float(max(
            np.max(np.abs(p.mean(axis=1)-r)),
            np.max(np.abs(p.mean(axis=0)-c)),
        ))

        if error < TOL:
            return p, {
                "iterations": iteration,
                "maximum_margin_error": error,
            }

    raise RuntimeError("Logistic fit failed")

def effect(a, b, pa, pb):

    observed = covariance(a, b)
    expected = covariance(pa, pb)

    return {
        "observed_covariance": observed,
        "analytic_expected_covariance": expected,
        "excess_covariance": observed - expected,
    }

def leave_one_out(a, b):

    u = a-a.mean(axis=1, keepdims=True)
    v = b-b.mean(axis=1, keepdims=True)

    n = a.shape[0]
    h = (u*v).mean(axis=1)

    up = (u.sum(axis=0)-u)/(n-1)
    vp = (v.sum(axis=0)-v)/(n-1)

    return (
        (h.sum()-h)/(n-1)
        - (up*vp).mean(axis=1)
    )

# Sanity checks.

checker = np.array(
    [[1, 0], [0, 1]], dtype=float
)

require(
    np.isclose(covariance(checker, checker), 0.25),
    "Positive covariance sanity check failed",
)

require(
    np.isclose(covariance(checker, 1-checker), -0.25),
    "Negative covariance sanity check failed",
)

print("[PASS] Mathematical sanity checks.", flush=True)

# Reconstruct metadata and correctness grids.

def reconstruct(item, expected):

    path = Path(item["local_path"])

    require(path.is_file(), f"Missing local data: {path}")

    require(
        path.stat().st_size == item["size_bytes"],
        f"File size mismatch: {path}",
    )

    actual = sha(path)

    require(
        actual == item["sha256"]
        == item["upstream_sha256"],
        f"Dataset hash mismatch: {path}",
    )

    print("[PASS] Dataset hash:", path.name, flush=True)

    parquet = pq.ParquetFile(path)

    require(
        set(COLUMNS).issubset(parquet.schema_arrow.names),
        "Required metadata columns missing",
    )

    nq, nf = expected.shape

    grid = np.full((nq, nf), -1, dtype=np.int8)

    qmap = {}
    fmap = {}
    metadata = {}

    row_count = 0

    for batch in parquet.iter_batches(
        batch_size=4096,
        columns=COLUMNS,
    ):

        for row in batch.to_pylist():

            require(
                row["model"].endswith(
                    MODELS[item["model_index"]]
                ),
                "Unexpected model",
            )

            require(
                row[DIMENSIONS[-1]] == 0,
                "Unexpected shot count",
            )

            q = row["sample_index"]

            require(isinstance(q, int), "Invalid question ID")

            values = [row[k] for k in FIELDS]

            require(
                all(v is not None for v in values),
                "Missing configuration value",
            )

            key = hashlib.sha256(
                canonical(values).encode("utf-8")
            ).digest()

            labels = tuple(canonical(v) for v in values)

            if key in metadata:
                require(
                    metadata[key] == labels,
                    "Inconsistent configuration identity",
                )
            else:
                metadata[key] = labels

            qi = qmap.setdefault(q, len(qmap))
            fi = fmap.setdefault(key, len(fmap))

            require(qi < nq and fi < nf, "Grid overflow")

            require(
                grid[qi, fi] == -1,
                "Duplicate configuration/question pair",
            )

            score = row["score"]

            require(score in (0, 1), "Nonbinary score")

            grid[qi, fi] = int(score)

            row_count += 1

    require(
        row_count == nq*nf
        and len(qmap) == nq
        and len(fmap) == nf
        and np.all(grid >= 0),
        "Incomplete reconstructed grid",
    )

    qkeys = sorted(qmap)
    fkeys = sorted(fmap)

    ordered = grid[np.ix_(
        [qmap[q] for q in qkeys],
        [fmap[f] for f in fkeys],
    )]

    require(
        np.array_equal(ordered, expected),
        "Reconstructed grid differs from P1-N5",
    )

    print(
        "[PASS] Exact correctness-grid reconstruction:",
        ordered.shape,
        flush=True,
    )

    return (
        qkeys,
        fkeys,
        [metadata[f] for f in fkeys],
    )

# Question influence analysis.

def question_analysis(a, b, pa, pb):

    contributions = (
        residual(a)*residual(b)
    ).mean(axis=1)

    loo = leave_one_out(a, b)
    expected_loo = leave_one_out(pa, pb)

    excess_loo = loo-expected_loo

    ranked = np.argsort(
        contributions, kind="stable"
    )

    removed = ranked[-10:]

    keep = np.ones(a.shape[0], dtype=bool)
    keep[removed] = False

    # Independently validate the vectorized LOO formula.

    require(
        np.isclose(
            loo[0],
            covariance(a[1:], b[1:]),
            atol=1e-12,
            rtol=0,
        ),
        "Leave-one-out formula mismatch",
    )

    report = {
        "positive_contributors": int(
            np.sum(contributions > 0)
        ),
        "total_questions": int(a.shape[0]),
        "median_contribution": float(
            np.median(contributions)
        ),
        "top_10_share_of_net_contribution": float(
            contributions[removed].sum()
            / contributions.sum()
        ),
        "minimum_loo_covariance": float(loo.min()),
        "maximum_loo_covariance": float(loo.max()),
        "minimum_loo_excess_covariance": float(
            excess_loo.min()
        ),
        "maximum_loo_excess_covariance": float(
            excess_loo.max()
        ),
        "all_loo_excess_positive": bool(
            np.all(excess_loo > 0)
        ),
        "top_10_removed": effect(
            a[keep], b[keep], pa[keep], pb[keep]
        ),
        "removed_row_indices": removed.tolist(),
    }

    return report, contributions, loo, excess_loo

# Configuration-family sensitivity analysis.

def configuration_analysis(a, b, pa, pb, metadata):

    output = []

    for column, factor in enumerate(FIELDS):

        if column == 0:
            continue

        levels = sorted(set(
            labels[column] for labels in metadata
        ))

        if len(levels) == 1:

            output.append({
                "factor": factor,
                "status": "CONSTANT",
                "value": levels[0],
            })

            continue

        print(
            "Factor:", factor,
            "| levels:", len(levels),
            flush=True,
        )

        entries = []

        for level in levels:

            mask = np.array([
                labels[column] == level
                for labels in metadata
            ])

            count = int(mask.sum())

            entry = {
                "level": level,
                "configurations": count,
                "within_level": None,
                "leave_level_out": None,
            }

            if count >= 2:

                entry["within_level"] = effect(
                    a[:, mask],
                    b[:, mask],
                    pa[:, mask],
                    pb[:, mask],
                )

            keep = ~mask

            if keep.sum() >= 2:

                entry["leave_level_out"] = effect(
                    a[:, keep],
                    b[:, keep],
                    pa[:, keep],
                    pb[:, keep],
                )

            entries.append(entry)

        within = [
            e["within_level"]["excess_covariance"]
            for e in entries
            if e["within_level"] is not None
        ]

        excluded = [
            e["leave_level_out"]["excess_covariance"]
            for e in entries
            if e["leave_level_out"] is not None
        ]

        output.append({
            "factor": factor,
            "status": "ANALYZED",
            "number_of_levels": len(levels),
            "eligible_within_level_count": len(within),
            "positive_within_level_count": sum(
                v > 0 for v in within
            ),
            "eligible_leave_level_out_count": len(excluded),
            "positive_leave_level_out_count": sum(
                v > 0 for v in excluded
            ),
            "minimum_leave_level_out_excess": (
                min(excluded) if excluded else None
            ),
            "levels": entries,
        })

    return output

# Whole-question profile permutation.
# Preserve every configuration coordinate in each
# residual question vector.

def profile_permutation(a, b, pa, pb, seed):

    ea = residual(a-pa)
    eb = residual(b-pb)

    n, f = a.shape

    scores = (ea @ eb.T)/f

    observed = float(np.mean(np.diag(scores)))

    ba = np.minimum(
        (a.mean(axis=1)*4).astype(int), 3
    )

    bb = np.minimum(
        (b.mean(axis=1)*4).astype(int), 3
    )

    strata = 4*ba + bb

    groups = [
        np.flatnonzero(strata == k)
        for k in np.unique(strata)
    ]

    movable = sum(
        len(g) for g in groups if len(g) > 1
    )

    require(movable > 0, "No movable question profiles")

    rng = np.random.default_rng(seed)

    samples = np.empty(N)

    index = np.arange(n)

    for i in range(N):

        perm = index.copy()

        for group in groups:
            perm[group] = rng.permutation(group)

        samples[i] = scores[index, perm].mean()

    require(
        np.isfinite(samples).all(),
        "Nonfinite profile-permutation samples",
    )

    p = float(
        (1+np.sum(samples >= observed))/(N+1)
    )

    return {
        "observed_profile_statistic": observed,
        "reference_mean": float(samples.mean()),
        "reference_std": float(samples.std(ddof=1)),
        "reference_interval_95": np.quantile(
            samples, [0.025, 0.975]
        ).tolist(),
        "p_upper": p,
        "replicates": N,
        "movable_questions": int(movable),
        "strata_sizes": {
            str(int(k)): int(np.sum(strata == k))
            for k in np.unique(strata)
        },
    }, samples

# Main execution.

reports = []

with zipfile.ZipFile(n5) as z5, \
     zipfile.ZipFile(n6) as z6:

    require(
        z5.testzip() is None and z6.testzip() is None,
        "Protected ZIP integrity failure",
    )

    manifest = json.loads(
        z5.read("dataset_manifest.json")
    )

    prior5 = json.loads(z5.read("summary.json"))
    prior6 = json.loads(z6.read("summary.json"))

    require(
        len(manifest) == 4,
        "Unexpected manifest length",
    )

    for bi, benchmark in enumerate(BENCHMARKS):

        print("\n" + "="*60, flush=True)
        print("BENCHMARK:", benchmark, flush=True)

        with np.load(
            io.BytesIO(
                z5.read(f"correctness_grid_{bi}.npz")
            ),
            allow_pickle=False,
        ) as grids:

            a = grids["model_a"].astype(np.float64)
            b = grids["model_b"].astype(np.float64)

        require(
            a.shape == b.shape == (100, 3822),
            "Unexpected input grid shape",
        )

        require(
            np.isin(a, [0, 1]).all()
            and np.isin(b, [0, 1]).all(),
            "Nonbinary input grid",
        )

        mapping = []

        for mi, grid in enumerate([a, b]):

            selected = [
                item for item in manifest
                if item["model_index"] == mi
                and item["benchmark_index"] == bi
            ]

            require(
                len(selected) == 1,
                "Ambiguous dataset selection",
            )

            mapping.append(
                reconstruct(selected[0], grid)
            )

        require(
            mapping[0] == mapping[1],
            "Cross-model metadata alignment failed",
        )

        qkeys, fkeys, metadata = mapping[0]

        save(f"configuration_map_{bi}.json", {
            "question_ids": qkeys,
            "fields": FIELDS,
            "configurations": [
                {
                    "column_index": i,
                    "identity_sha256": key.hex(),
                    "factor_values": list(labels),
                }
                for i, (key, labels) in enumerate(
                    zip(fkeys, metadata)
                )
            ],
        })

        print(
            "[PASS] Configuration metadata aligned.",
            flush=True,
        )

        pa, fit_a = fit_logistic(a)
        pb, fit_b = fit_logistic(b)

        full = effect(a, b, pa, pb)

        prior_observed = (
            prior5["benchmark_results"][bi]
            ["correctness_covariance"]["residual"]
        )

        require(
            np.isclose(
                full["observed_covariance"],
                prior_observed,
                atol=1e-12,
                rtol=0,
            ),
            "Baseline covariance replay failed",
        )

        r2_metric = (
            prior6["benchmark_results"][bi]
            ["references"][2]["metrics"][1]
        )

        full["previous_R2_simulated_mean"] = (
            r2_metric["reference_mean"]
        )

        print("Full-grid effect:", full, flush=True)

        questions, contributions, loo, excess = (
            question_analysis(a, b, pa, pb)
        )

        print(
            "Question robustness:",
            json.dumps(questions),
            flush=True,
        )

        families = configuration_analysis(
            a, b, pa, pb, metadata
        )

        permutation, samples = profile_permutation(
            a, b, pa, pb, SEED+bi
        )

        np.savez_compressed(
            root/f"robustness_arrays_{bi}.npz",
            question_contributions=contributions,
            leave_one_out_covariance=loo,
            leave_one_out_excess_covariance=excess,
            profile_permutation_samples=samples,
        )

        print(
            "Profile permutation:",
            json.dumps(permutation),
            flush=True,
        )

        reports.append({
            "benchmark": benchmark,
            "shape": list(a.shape),
            "full_grid_effect": full,
            "logistic_fit_a": fit_a,
            "logistic_fit_b": fit_b,
            "question_robustness": questions,
            "configuration_families": families,
            "profile_permutation": permutation,
        })

# Holm correction across the two profile tests.

order = sorted(
    range(len(reports)),
    key=lambda i: reports[i]
    ["profile_permutation"]["p_upper"],
)

running = 0.0

for rank, i in enumerate(order):

    result = reports[i]["profile_permutation"]

    adjusted = min(
        1.0,
        (len(order)-rank)*result["p_upper"],
    )

    running = max(running, adjusted)

    result["p_upper_holm"] = running
    result["upper_tail_supported"] = bool(
        running <= ALPHA
    )

# Report all sensitivity outcomes, including failures.

for i, report in enumerate(reports):

    families = [
        f for f in report["configuration_families"]
        if f["status"] == "ANALYZED"
    ]

    q = report["question_robustness"]

    report["robustness_checks"] = {
        "all_leave_one_question_out_excess_positive": (
            q["all_loo_excess_positive"]
        ),
        "top_10_question_removal_excess_positive": (
            q["top_10_removed"]["excess_covariance"] > 0
        ),
        "all_eligible_leave_level_out_excess_positive": (
            bool(families) and all(
                f["eligible_leave_level_out_count"] > 0
                and f["positive_leave_level_out_count"]
                == f["eligible_leave_level_out_count"]
                for f in families
            )
        ),
        "profile_permutation_supported": (
            report["profile_permutation"]
            ["upper_tail_supported"]
        ),
    }

    save(f"benchmark_summary_{i}.json", report)

require(
    sha(root/"analysis_plan.json") == plan_hash,
    "Locked protocol changed during execution",
)

require(
    sha(n5) == plan["protected_inputs"]["P1-N5"]
    and sha(n6) == plan["protected_inputs"]["P1-N6"],
    "Protected evidence changed",
)

summary = {
    "stage": "P1-N7",
    "execution_status": "COMPLETE",
    "scientific_decision": "PENDING_COORDINATOR_REVIEW",
    "plan_sha256": plan_hash,
    "source_sha256": sha(Path(__file__)),
    "input_archive_hashes": plan["protected_inputs"],
    "python_version": sys.version,
    "numpy_version": np.__version__,
    "pyarrow_version": pyarrow.__version__,
    "benchmark_results": reports,
    "profile_permutation_replicates": N*len(reports),
    "model_inference": 0,
    "training_steps": 0,
    "weight_modifications": 0,
    "new_downloads": 0,
    "raw_question_text_exported": False,
    "raw_prompt_text_exported": False,
    "elapsed_seconds": time.perf_counter()-started,
}

save("summary.json", summary)

print("\n========== FINAL P1-N7 RESULTS ==========")

for report in reports:

    print("\nBENCHMARK:", report["benchmark"])
    print(
        "Full-grid effect:",
        json.dumps(report["full_grid_effect"], indent=2),
    )
    print(
        "Robustness checks:",
        json.dumps(report["robustness_checks"], indent=2),
    )
    print(
        "Question robustness:",
        json.dumps(report["question_robustness"], indent=2),
    )
    print(
        "Profile permutation:",
        json.dumps(report["profile_permutation"], indent=2),
    )

    print("\nConfiguration factor summaries:")

    for factor in report["configuration_families"]:

        compact = {
            k: v for k, v in factor.items()
            if k != "levels"
        }

        print(json.dumps(compact, indent=2))

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Report SHA256:", sha(root/"summary.json"))
print("P1-N7 COMPLETE")