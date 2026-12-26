from __future__ import annotations

import argparse
import json
from pathlib import Path

from stats import bootstrap_diff_ci, summarize_records


def load_records(run_dir: Path) -> list[dict]:
    p = run_dir / "records.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def score_vector(records: list[dict], valid_only: bool = False) -> list[float]:
    if valid_only:
        return [float(r["capability_score"]) * 100.0 for r in records if r.get("schema_valid")]
    return [
        float(r["capability_score"]) * 100.0 if (r.get("schema_valid") and r.get("non_trivial")) else 0.0
        for r in records
    ]


def group_by_suite_family(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in records:
        out.setdefault(f"{r['suite']}:{r['family']}", []).append(r)
        out.setdefault(f"{r['suite']}:__all__", []).append(r)
    return out


def analyze(arm_dirs: dict[str, Path], out_json: Path, out_md: Path) -> dict:
    arm_records = {arm: load_records(d) for arm, d in arm_dirs.items()}
    grouped = {arm: group_by_suite_family(recs) for arm, recs in arm_records.items()}
    all_keys = sorted({k for g in grouped.values() for k in g.keys()})

    tables: dict[str, dict] = {}
    for key in all_keys:
        tables[key] = {}
        for arm in arm_dirs:
            recs = grouped[arm].get(key, [])
            if recs:
                tables[key][arm] = summarize_records(recs)

    comparisons: dict[str, dict] = {}
    base_arms = [b for b in ("native", "native_cheatsheet") if b in arm_dirs]
    for arm in arm_dirs:
        if arm in base_arms:
            continue
        comparisons[arm] = {}
        for base in base_arms:
            comp_for_base = {}
            for key in all_keys:
                ra = grouped[arm].get(key, [])
                rb = grouped[base].get(key, [])
                if not ra or not rb:
                    continue
                comp_for_base[key] = {
                    "score_all_diff": bootstrap_diff_ci(score_vector(ra, False), score_vector(rb, False)),
                    "score_valid_only_diff": bootstrap_diff_ci(score_vector(ra, True), score_vector(rb, True)),
                }
            comparisons[arm][base] = comp_for_base

    payload = {"arms": {k: str(v) for k, v in arm_dirs.items()}, "tables": tables, "comparisons": comparisons}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "| Suite:Family | Arm | n | Valid k/n (95% Wilson CI) | Score All (95% CI) | Score Valid-Only (95% CI, k) | Failures |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for key in all_keys:
        for arm, stats in tables[key].items():
            vr = 100.0 * stats["valid_rate"]
            vlo, vhi = 100.0 * stats["valid_ci95"][0], 100.0 * stats["valid_ci95"][1]
            sa = stats["score_all"]
            sv = stats["score_valid_only"]
            sv_str = (
                f"{sv['mean']:.2f} [{sv['lo']:.2f}, {sv['hi']:.2f}] (k={sv['n']})"
                if sv["n"] > 0
                else "n/a (k=0)"
            )
            fail_str = ", ".join(f"{fk}:{fv}" for fk, fv in sorted(stats["failures"].items())) or "none"
            lines.append(
                f"| {key} | {arm} | {stats['n']} | {stats['valid_k']}/{stats['n']} ({vr:.1f}%, [{vlo:.1f}%, {vhi:.1f}%]) | "
                f"{sa['mean']:.2f} [{sa['lo']:.2f}, {sa['hi']:.2f}] | {sv_str} | {fail_str} |"
            )

    lines.append("")
    lines.append("## Difference CIs (arm - baseline)")
    lines.append("")
    lines.append("| Suite:Family | Arm vs Base | Diff Score All [95% CI] | Diff Valid-Only [95% CI] |")
    lines.append("| --- | --- | --- | --- |")
    for arm, base_map in comparisons.items():
        for base, key_map in base_map.items():
            for key, d in key_map.items():
                if not (key.endswith(":__all__") or key.startswith("classic_control:") or key.startswith("qwen_schema:")):
                    continue
                da = d["score_all_diff"]
                dv = d["score_valid_only_diff"]
                dv_str = f"{dv['diff']:+.2f} [{dv['lo']:+.2f}, {dv['hi']:+.2f}]" if dv["na"] > 0 and dv["nb"] > 0 else "n/a"
                lines.append(f"| {key} | {arm} - {base} | {da['diff']:+.2f} [{da['lo']:+.2f}, {da['hi']:+.2f}] | {dv_str} |")

    out_md.write_text("\n".join(lines) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="name=dir")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()
    arm_dirs = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        arm_dirs[name] = Path(path)
    analyze(arm_dirs, Path(args.out_json), Path(args.out_md))


if __name__ == "__main__":
    main()
