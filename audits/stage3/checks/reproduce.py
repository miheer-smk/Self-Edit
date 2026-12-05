"""Run from the source root on R1 or its Stage 3 successor. Synthetic and public only."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests/r1")]
import fixture
from selfedit.r1 import decide, final, records, evidence, operator

with TemporaryDirectory() as folder:
    path = Path(folder) / "ledger.json"
    p = fixture.make(tuple(i for i in fixture.items() if i.role in records.OPEN))
    ledger = evidence.read_bound(path, decide.freeze(p, fixture.approve(p), path))
    final._check(ledger)
    print("Original public replay: PASS")
    altered = operator.restore_image(ledger["plan"]["clean"])
    altered[0, 2] = 0.3
    ledger["plan"]["clean"] = operator.snapshot(altered)
    ledger["approval"]["plan_sha256"] = evidence.digest(ledger["plan"])
    for name, fn in (
        ("Worker", lambda: decide.freeze(ledger["plan"], fixture.approve(ledger["plan"]),
                                         Path(folder) / "unexpected.json")),
        ("Replay", lambda: final._check(ledger)),
    ):
        try:
            fn()
        except ValueError as exc:
            print(f"{name}: REJECTED ({exc})")
        else:
            print(f"{name}: ACCEPTED inconsistent plan")
    print("No private material created or accessed.")
