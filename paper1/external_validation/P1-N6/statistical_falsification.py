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

root = Path(os.environ["P1_N6_RUN"])
archive = Path(os.environ["P1_N5_ARCHIVE"])

N = 999
SEED = 6101
ALPHA = 0.05
TOL = 1e-8

METRICS = [
    "within_question_covariance",
    "residual_covariance",
    "residual_comparative_variance_share",
]

REFERENCES = [
    "R0_independent_bernoulli",
    "R1_question_conditioned_permutation",
    "R2_question_configuration_logistic",
]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, obj):
    (root / name).write_text(
        json.dumps(obj, indent=2, allow_nan=False),
        encoding="utf-8",
    )

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

started = time.perf_counter()

require(
    sha(archive) ==
    "2a0157435d31f9fc8c0b144a1e026e2a895f83296da439a6eceb9f1eb3f08c01",
    "Protected input mismatch",
)

plan = {
    "stage": "P1-N6",
    "input_archive_sha256": sha(archive),
    "benchmarks": [
        "professional_law",
        "high_school_chemistry",
    ],
    "reference_models": {
        REFERENCES[0]: (
            "Independent Bernoulli draws at each model's "
            "observed global accuracy."
        ),
        REFERENCES[1]: (
            "Keep model A fixed; independently permute "
            "model B within each question. Preserve both "
            "models' exact per-question correctness counts."
        ),
        REFERENCES[2]: (
            "Independent Bernoulli draws from separately "
            "fitted additive question and configuration "
            "logistic probability models."
        ),
    },
    "metrics": METRICS,
    "replicates_per_reference": N,
    "seed": SEED,
    "rng": "NumPy default_rng",
    "primary_tail": "upper",
    "lower_tail": "descriptive_only",
    "multiplicity": "Holm across all 18 upper-tail tests",
    "alpha": ALPHA,
    "logistic_margin_tolerance": TOL,
    "logistic_max_iterations": 300,
    "reference_type": (
        "R0 and R2 are fitted plug-in simulation references; "
        "R1 is a conditional permutation reference."
    ),
    "report_all_results": True,
    "model_inference": 0,
    "training_steps": 0,
    "weight_modifications": 0,
    "new_downloads": 0,
}

save("analysis_plan.json", plan)
plan_hash = sha(root / "analysis_plan.json")

print("Locked plan SHA256:", plan_hash, flush=True)

def metrics(a, b):
    x = a.astype(np.float64)
    y = b.astype(np.float64)

    xm = x.mean()
    ym = y.mean()

    xq = x.mean(axis=1)
    yq = y.mean(axis=1)

    xf = x.mean(axis=0)
    yf = y.mean(axis=0)

    total = np.mean(x * y) - xm * ym
    qcov = np.mean(xq * yq) - xm * ym
    fcov = np.mean(xf * yf) - xm * ym

    within = total - qcov
    residual = within - fcov

    d = y - x
    variance = np.var(d)

    require(variance > 0, "Degenerate variance")

    qvar = np.var(d.mean(axis=1))
    fvar = np.var(d.mean(axis=0))

    share = (variance - qvar - fvar) / variance

    return np.array(
        [within, residual, share],
        dtype=np.float64,
    )

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

def fit_additive_logistic(x):
    r = x.mean(axis=1)
    c = x.mean(axis=0)

    require(
        np.all((r > 0) & (r < 1)),
        "Boundary question margin encountered",
    )
    require(
        np.all((c > 0) & (c < 1)),
        "Boundary configuration margin encountered",
    )

    u = np.log(r / (1-r))
    v = np.zeros(c.size)

    for iteration in range(1, 301):
        p = sigmoid(u[:, None] + v[None, :])

        denominator = np.maximum(
            (p * (1-p)).mean(axis=1), 1e-12
        )

        u += np.clip(
            (r - p.mean(axis=1)) / denominator,
            -2, 2,
        )

        p = sigmoid(u[:, None] + v[None, :])

        denominator = np.maximum(
            (p * (1-p)).mean(axis=0), 1e-12
        )

        v += np.clip(
            (c - p.mean(axis=0)) / denominator,
            -2, 2,
        )

        shift = v.mean()
        v -= shift
        u += shift

        p = sigmoid(u[:, None] + v[None, :])

        error = float(max(
            np.max(np.abs(p.mean(axis=1) - r)),
            np.max(np.abs(p.mean(axis=0) - c)),
        ))

        if error < TOL:
            return p, {
                "iterations": iteration,
                "maximum_margin_error": error,
                "min_probability": float(p.min()),
                "max_probability": float(p.max()),
            }

    raise RuntimeError("Additive probability fit failed")

def summarize_reference(observed, samples):
    results = []

    for j, name in enumerate(METRICS):
        values = samples[:, j]
        obs = float(observed[j])

        upper = float(
            (1 + np.sum(values >= obs)) / (N + 1)
        )
        lower = float(
            (1 + np.sum(values <= obs)) / (N + 1)
        )

        results.append({
            "metric": name,
            "observed": obs,
            "reference_mean": float(values.mean()),
            "reference_std": float(values.std(ddof=1)),
            "reference_interval_95": (
                np.quantile(values, [0.025, 0.975]).tolist()
            ),
            "observed_minus_reference_mean": (
                obs - float(values.mean())
            ),
            "p_upper": upper,
            "p_lower_descriptive": lower,
        })

    return results

# Mathematical sanity checks.

checker = np.array([[1, 0], [0, 1]])
opposite = 1 - checker

test = metrics(checker, opposite)

require(
    np.allclose(test, [-0.25, -0.25, 1.0]),
    "Covariance sanity test failed",
)

print("[PASS] Mathematical sanity checks.", flush=True)

reports = []
all_tests = []

with zipfile.ZipFile(archive) as z:

    require(
        z.testzip() is None,
        "Input ZIP CRC failed",
    )

    baseline = json.loads(z.read("summary.json"))

    for bi, benchmark in enumerate(plan["benchmarks"]):

        print("\n" + "="*60, flush=True)
        print("BENCHMARK:", benchmark, flush=True)

        with np.load(
            io.BytesIO(z.read(f"correctness_grid_{bi}.npz")),
            allow_pickle=False,
        ) as grids:
            a = grids["model_a"].copy()
            b = grids["model_b"].copy()

        require(
            a.shape == b.shape == (100, 3822),
            "Unexpected correctness-grid dimensions",
        )
        require(
            np.isin(a, [0, 1]).all()
            and np.isin(b, [0, 1]).all(),
            "Non-binary correctness values",
        )

        observed = metrics(a, b)

        prior = baseline["benchmark_results"][bi]

        expected_metrics = [
            prior["within_question_covariance"],
            prior["correctness_covariance"]["residual"],
            prior["residual_comparative_variance_share"],
        ]

        require(
            np.allclose(
                observed,
                expected_metrics,
                atol=1e-12,
                rtol=0,
            ),
            "P1-N5 numerical replay mismatch",
        )

        print("[PASS] P1-N5 statistics reproduced.", flush=True)

        pa, fit_a = fit_additive_logistic(a)
        pb, fit_b = fit_additive_logistic(b)

        print("[PASS] Additive logistic margins fitted.", flush=True)
        print("Model A:", fit_a, flush=True)
        print("Model B:", fit_b, flush=True)

        report = {
            "benchmark": benchmark,
            "shape": list(a.shape),
            "observed": dict(zip(
                METRICS,
                observed.tolist(),
            )),
            "logistic_fit_a": fit_a,
            "logistic_fit_b": fit_b,
            "references": [],
        }

        for ri, reference in enumerate(REFERENCES):

            print("\nREFERENCE:", reference, flush=True)

            rng = np.random.default_rng(
                np.random.SeedSequence([SEED, bi, ri])
            )

            samples = np.empty((N, len(METRICS)))

            for i in range(N):

                if ri == 0:
                    aa = (
                        rng.random(a.shape, dtype=np.float32)
                        < a.mean()
                    )
                    bb = (
                        rng.random(b.shape, dtype=np.float32)
                        < b.mean()
                    )

                elif ri == 1:
                    aa = a
                    bb = rng.permuted(b, axis=1)

                    if i == 0:
                        require(
                            np.array_equal(
                                bb.sum(axis=1),
                                b.sum(axis=1),
                            ),
                            "Permutation margins changed",
                        )

                else:
                    aa = (
                        rng.random(a.shape, dtype=np.float32)
                        < pa
                    )
                    bb = (
                        rng.random(b.shape, dtype=np.float32)
                        < pb
                    )

                samples[i] = metrics(aa, bb)

                if (i+1) % 100 == 0 or i+1 == N:
                    print(
                        f"Replicates: {i+1}/{N}",
                        flush=True,
                    )

            require(
                np.isfinite(samples).all(),
                "Nonfinite simulation metrics",
            )

            np.savez_compressed(
                root / f"reference_samples_{bi}_{ri}.npz",
                samples=samples,
                observed=observed,
            )

            results = summarize_reference(
                observed, samples
            )

            report["references"].append({
                "reference": reference,
                "replicates": N,
                "metrics": results,
            })

            for result in results:
                all_tests.append(result)

                print(
                    result["metric"],
                    "| observed:", round(result["observed"], 8),
                    "| reference:", round(result["reference_mean"], 8),
                    "| p_upper:", result["p_upper"],
                    flush=True,
                )

        reports.append(report)

# Holm adjustment across 2 x 3 x 3 = 18 tests.

require(
    len(all_tests) == 18,
    "Unexpected hypothesis-test count",
)

order = sorted(
    range(len(all_tests)),
    key=lambda i: all_tests[i]["p_upper"],
)

running = 0.0
m = len(order)

for rank, idx in enumerate(order):
    adjusted = min(
        1.0,
        (m-rank) * all_tests[idx]["p_upper"],
    )

    running = max(running, adjusted)

    all_tests[idx]["p_upper_holm"] = running
    all_tests[idx]["upper_tail_supported"] = bool(
        running <= ALPHA
    )

for i, report in enumerate(reports):
    save(f"benchmark_summary_{i}.json", report)

require(
    sha(root / "analysis_plan.json") == plan_hash,
    "Locked protocol changed during execution",
)

summary = {
    "stage": "P1-N6",
    "execution_status": "COMPLETE",
    "scientific_decision": "PENDING_COORDINATOR_REVIEW",
    "plan_sha256": plan_hash,
    "source_sha256": sha(Path(__file__)),
    "input_archive_sha256": sha(archive),
    "numpy_version": np.__version__,
    "python_version": sys.version,
    "total_reference_replicates": N * 2 * 3,
    "comparisons": len(all_tests),
    "holm_supported_upper_tail_comparisons": sum(
        t["upper_tail_supported"] for t in all_tests
    ),
    "benchmark_results": reports,
    "model_inference": 0,
    "training_steps": 0,
    "weight_modifications": 0,
    "new_downloads": 0,
    "elapsed_seconds": time.perf_counter() - started,
}

save("summary.json", summary)

print("\n========== FINAL P1-N6 RESULTS ==========")
print(json.dumps(summary, indent=2))
print("\nReport SHA256:", sha(root / "summary.json"))
print("P1-N6 COMPLETE")