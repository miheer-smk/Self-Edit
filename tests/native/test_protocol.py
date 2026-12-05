"""CPU byte vectors, records, model-free release denials and host control flow."""
import struct
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from selfedit.native import canary, protocol as api, transaction as tx
from selfedit.r1.decide import Approval
from selfedit.r1.evidence import digest, publish
from selfedit.r1.operator import Permit


def words(*values):
    return struct.pack("<" + "H" * len(values), *values)


class PublicContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.raw = words(0x3f80, 0x8000, 0x4000, 0x3f81)
        self.req = api.canary_request()
        self.p = api.plan("disposable", canary.PERMIT, self.req, (2, 2), self.raw)
        self.approval = Approval("operator", "test-only", digest(self.p))

    def test_bf16_ties_both_directions_and_signed_zero(self):
        # Multiplying 1 and 2 by 1+2^-8 gives exact halfway cases.
        self.assertEqual(api.reference(self.raw, (2, 2), 0, 1.00390625),
                         words(0x3f80, 0x8000, 0x4000, 0x3f81))
        self.assertEqual(api.reference(words(0x3f80, 0xbf80), (2, 1), 0, 1.01171875),
                         words(0x3f82, 0xbf82))
        self.assertEqual(api.reference(words(0x8000, 0, 1, 3), (4, 1), 0, .5),
                         words(0x8000, 0, 0, 2))
        self.assertEqual(api.reference(self.raw, (2, 2), 0, .5),
                         words(0x3f00, 0x8000, 0x3f80, 0x3f81))

    def test_finite_fp32_rounding_to_infinite_bf16_rejected(self):
        for factor in (1.003, 2.):
            with self.assertRaises(FloatingPointError):
                api.reference(words(0x7f7f), (1, 1), 0, factor)
        for value in (0x7f80, 0xff80, 0x7fc0):
            with self.assertRaises(ValueError):
                api.plan("disposable", canary.PERMIT, self.req, (1, 1), words(value))

    def test_canonical_plan_and_typed_approval(self):
        api.authorize(self.p, self.approval)
        self.assertEqual(api.validate(self.p, self.raw), (0, .5))
        for field, value in (("device", "cpu"), ("stride", [1, 2]), ("offset", 1),
                             ("shape", [4, 2]), ("dtype", "float16"), ("scope", "canary"),
                             ("source", {}), ("retention", "persistent"), ("extra", "x")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                api.validate({**self.p, field: value}, self.raw)
        for bad in (None, asdict(self.approval), replace(self.approval, plan_sha256="0" * 64)):
            with self.assertRaises(PermissionError):
                api.authorize(self.p, bad)
        with self.assertRaises(ValueError):
            api.authorize(self.p, replace(self.approval, ticket=" "))
        with self.assertRaises(ValueError):
            api.validate(self.p, self.raw[::-1])

    def test_exact_column_budget_and_scope(self):
        for permit in (Permit(api.CANARY, (0, 1), 1), Permit(api.CANARY, (0,), 2)):
            with self.assertRaises(ValueError):
                api.plan("disposable", permit, self.req, (2, 2), self.raw)
        for name in ("lm_head.weight", "model.layers.0.mlp.gate.weight",
                     "model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight"):
            with self.assertRaises(ValueError):
                Permit(name, (0,), 1)
        for req in (dict(self.req, column=True), dict(self.req, factor=0.),
                    dict(self.req, name="alias"), dict(self.req, persist=True)):
            with self.assertRaises(ValueError):
                api.plan("disposable", canary.PERMIT, req, (2, 2), self.raw)
        with self.assertRaises(ValueError):
            api.plan("disposable", canary.PERMIT, self.req, (33, 1), bytes(66))

    def ledger(self, passed=True):
        start = {"schema": api.SCHEMA, "approval": asdict(self.approval), "plan": self.p}
        receipt = publish(self.folder / "started.json", start)
        status = "accepted" if passed else "rejected"
        after = words(0x3f00, 0x8000, 0x3f80, 0x3f81)
        return {**start, "status": status, "start_sha256": receipt, "events": [
            {"event": "requested", "request": self.req},
            {"event": "attempted", "before": api.sha(self.raw)},
            {"event": "written", "after": api.sha(after)},
            {"event": "observed", "passed": passed},
            {"event": "restored", "sha256": api.sha(self.raw)},
            {"event": status, "retained": False}]}

    def test_independent_replay_and_rehashed_inconsistencies(self):
        good = self.ledger()
        path = self.folder / "record"
        anchor = publish(path, good)
        with patch.object(tx, "_run", side_effect=AssertionError), \
                patch.object(tx, "torch_api", side_effect=AssertionError):
            self.assertEqual(api.replay(path, anchor, self.approval, self.raw), "accepted")
        for i, mutate in enumerate((
                lambda d: d["events"][2].update(after="0" * 64),
                lambda d: d["events"][4].update(sha256="1" * 64),
                lambda d: d["events"][-1].update(retained=True),
                lambda d: d["events"].pop(1), lambda d: d.update(status="aborted"),
                lambda d: d["events"][3].update(passed=False),
                lambda d: d["approval"].update(ticket="different"),
                lambda d: d.update(start_sha256="0" * 64))):
            altered = deepcopy(good)
            mutate(altered)
            other = self.folder / str(i)
            fresh = publish(other, altered)
            for actual in (anchor, fresh):
                with self.subTest(case=i), self.assertRaises(ValueError):
                    api.replay(other, actual, self.approval, self.raw)

    def test_rejected_trial_and_missing_start(self):
        path = self.folder / "record"
        anchor = publish(path, self.ledger(False))
        self.assertEqual(api.replay(path, anchor, self.approval, self.raw), "rejected")
        start = self.folder / "started.json"
        start.chmod(0o600)
        start.unlink()
        with self.assertRaises(FileNotFoundError):
            api.replay(path, anchor, self.approval, self.raw)

    def test_canary_denied_before_checkpoint_or_loader(self):
        with patch.object(canary, "_checkpoint", side_effect=AssertionError), \
                patch.object(canary, "_load", side_effect=AssertionError):
            for invalid in (None, self.approval, canary.Release(self.approval, "X", "", "")):
                with self.assertRaises(PermissionError):
                    canary.run_once(self.folder, self.folder, invalid, self.folder)
        with self.assertRaises(ValueError):
            canary.proposal(self.folder)

    def test_unverified_or_stale_g4a_denied(self):
        path = self.folder / "gate"
        key = publish(path, {"status": "PASS", "gate": "G4A", "source": {}, "skipped": 1})
        release = canary.Release(self.approval, "review", key, canary.OWNER_ACTION)
        with self.assertRaises(PermissionError):
            canary._release(release, path, self.p)
        with self.assertRaises(ValueError):
            canary._release(replace(release, acceptance_sha256="0" * 64), path, self.p)

    def test_host_rollback_rescue_and_quarantine_branch(self):
        # Only exercise host exception handling here. These mocks do not test CUDA.
        b = SimpleNamespace(tensor=None)
        live = SimpleNamespace(device="mock")
        for succeeds in (True, False):
            events = []
            with patch.object(tx, "_sync"), patch.object(tx, "_check"), \
                    patch.object(tx, "_poisoned", False), patch.object(tx, "_rescue") as rescue, \
                    patch.object(tx, "_restore", side_effect=OSError), \
                    patch.object(tx, "_bytes", return_value=self.raw if succeeds else b""):
                with self.assertRaises(RuntimeError if succeeds else tx.RollbackError):
                    tx._rollback(b, self.p, live, None, self.raw, events)
                rescue.assert_called_once()
                self.assertEqual(tx._poisoned, not succeeds)
                self.assertEqual(events[-1]["event"],
                                 "restored_after_retry" if succeeds else "rollback_unverified")

    def test_real_scope_cannot_bypass_release_at_low_level(self):
        p = {**self.p, "scope": "canary"}
        fake = tx._Binding(None, None, None, (), p, digest(p))
        with patch.object(tx, "_check", side_effect=AssertionError), \
                self.assertRaises(PermissionError):
            tx._run(fake, replace(self.approval, plan_sha256=digest(p)),
                    self.folder / "blocked", lambda: True)
        self.assertFalse((self.folder / "blocked").exists())
