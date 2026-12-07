"""Check curated snapshot integrity and selected aggregate calculations; no inference."""
from pathlib import Path
import hashlib, json, math
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper1"
def load(p): return json.loads(p.read_text(encoding="utf-8-sig"))
files = load(P / "provenance/public_files.json")
for item in files:
    p = ROOT / item["path"]
    assert p.is_file(), p
    assert hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"], p
r = load(P / "methodology/replay_results.json")["replay"]
d = [[e-b for e,b in zip(x["edited_margins"],x["base_margins"])] for x in r["rows"]]
assert sum(a*b<0 for a,b in d) == r["opposite_direction_count"] == 35
assert math.isclose(math.sqrt(sum(((a+b)/2)**2 for a,b in d)/len(d)),r["rms_layout_average"])
assert math.isclose(math.sqrt(sum(((a-b)/2)**2 for a,b in d)/len(d)),r["rms_layout_contrast"])
n=load(P / "scoring/P1-N4H/summary.json")
assert n["records_checked"]==1528800
assert [x["population_counts"]["01"]-x["population_counts"]["10"] for x in n["benchmark_results"]]==[8532,915]
s=load(P / "scoring/P1-S3/aggregate_summary.json")["matrix"]
assert sum(sum(x.values()) for x in s.values())==192
assert sum(s["C"].values())==12 and sum(s["I"].values())==19 and sum(s["U"].values())==161
print(f"PASS: {len(files)} curated files and selected aggregate calculations. No inference.")
