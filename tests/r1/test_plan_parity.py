"""Public-plan validation, independently replayed events and pre-opening custody."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from fixture import approve, items, make, proposal
from selfedit.r1 import decide, final
from selfedit.r1.evidence import digest, publish, read_bound
from selfedit.r1.operator import restore_image, snapshot
from selfedit.r1.records import OPEN


class Parity(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.private = self.root / "never-created"
        self.public = tuple(i for i in items() if i.role in OPEN)
        p = make(self.public)
        path = self.root / "valid"
        self.anchor = decide.freeze(p, approve(p), path)
        self.valid = read_bound(path, self.anchor)
        final._check(self.valid)
        self.serial = 0

    def blocked(self, ledger, *, old_anchor=False):
        self.serial += 1
        path = self.root / str(self.serial)
        sha = publish(path, ledger)  # fresh test anchor to isolate semantic validation
        if old_anchor:
            sha = self.anchor
        with patch.object(final, "read_bound", wraps=read_bound) as reads, \
                patch.object(final, "publish") as writes, self.assertRaises(ValueError):
            final.release(path, sha, self.private, "0" * 64, "synthetic")
        reads.assert_called_once_with(path, sha)
        writes.assert_not_called()
        self.assertFalse(self.private.exists())

    def both_reject(self, p, reason="."):
        ledger = deepcopy(self.valid)
        ledger["plan"] = p
        ledger["approval"]["plan_sha256"] = digest(p)
        self.assertEqual(ledger["events"], self.valid["events"])
        output = self.root / "should-not-freeze"
        with self.assertRaisesRegex(ValueError, reason):
            decide.freeze(p, approve(p), output)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, reason):
            final._check(ledger)
        self.blocked(ledger)

    def test_coordinator_rehashed_clean_outside_columns(self):
        p = deepcopy(self.valid["plan"])
        self.assertEqual(p["permit"]["columns"], [0, 1])
        clean = restore_image(p["clean"])
        clean[0, 2] = 0.3
        p["clean"] = snapshot(clean)
        self.both_reject(p, "synthetic defect outside allowlist")

    def test_signed_zero_in_unselected_plant(self):
        p = deepcopy(self.valid["plan"])
        self.assertEqual(self.valid["decision"]["selected"], 1)
        a = restore_image(p["plants"][0])
        self.assertTrue(np.signbit(a[0, 2]))
        a[0, 2] = 0.0
        p["plants"][0] = snapshot(a)
        self.both_reject(p, "outside allowlist")

    def test_clean_diagnostic_labels(self):
        p = deepcopy(self.valid["plan"])
        a = restore_image(p["clean"])
        a[0, 0] = 0.8
        p["clean"] = snapshot(a)
        self.both_reject(p, "clean labels")

    def test_rehashed_contract_variants(self):
        for path, value in (
            ("seed", True), ("seed", -1), ("backend", "cuda"), ("run_id", " "),
            ("policy", "different"), ("unrecorded", 0), ("fixture_only", 1),
            ("target", "other"), ("permit.columns", [0, 1, 3]),
            ("permit.columns", [0, 0]), ("permit.unused", "x"),
            ("environment.device", "gpu"), ("environment.checkpoint_loaded", True),
            ("environment.numpy", "unknown"), ("environment.source_sha256", {}),
            ("clean.shape", [4, 6]), ("requests", {}), ("requests", []),
            ("plants", []), ("plants", [None]), ("public_sha256", "x"),
            ("public.items", [{}]), ("public.items", [None]),
        ):
            with self.subTest(field=path, value=value):
                p = deepcopy(self.valid["plan"])
                obj = p
                *keys, field = path.split(".")
                for k in keys:
                    obj = obj[k]
                obj[field] = value
                self.both_reject(p)

    def test_out_of_bounds_public_item_with_new_public_digest(self):
        p = deepcopy(self.valid["plan"])
        p["public"]["items"][0]["row"] = 8
        p["public_sha256"] = digest(p["public"])
        self.both_reject(p, "item outside tensor")

    def test_envelope_events_and_approval(self):
        for mutate in (
            lambda x: x.update(extra=True),
            lambda x: x["approval"].update(extra=True),
            lambda x: x["approval"].update(ticket=" "),
            lambda x: x["approval"].update(plan_sha256="0" * 64),
            lambda x: x["events"][0]["candidates"].reverse(),
            lambda x: x["events"].append(x["events"][-1]),
            lambda x: x["decision"].update(stop="budget"),
        ):
            with self.subTest(mutation=mutate):
                ledger = deepcopy(self.valid)
                mutate(ledger)
                self.blocked(ledger)

    def test_external_anchor_precedes_semantics(self):
        ledger = deepcopy(self.valid)
        ledger["plan"]["seed"] += 1
        ledger["approval"]["plan_sha256"] = digest(ledger["plan"])
        final._check(ledger)  # valid plan and trace, different bytes
        with patch.object(final, "_check", side_effect=AssertionError("unexpected replay")):
            self.blocked(ledger, old_anchor=True)

    def test_independent_replay_including_rejected_requests(self):
        path = self.root / "invalid-request"
        p = make(self.public, [proposal(float("nan")), proposal(2, column=-1), proposal(.25)])
        ledger = read_bound(path, decide.freeze(p, approve(p), path))
        with patch.object(decide, "_decisions", side_effect=AssertionError), \
                patch.object(decide, "_trial", side_effect=AssertionError):
            final._check(ledger)
            ledger["events"][3]["attempted"] = True
            self.blocked(ledger)
