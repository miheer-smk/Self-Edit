"""Operator authorization, strict addresses, exact rollback and decision events."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fixture import NAME, PERMIT, approve, items, make, matrices, proposal
from selfedit.r1 import decide, operator
from selfedit.r1.evidence import digest, read_bound
from selfedit.r1.operator import Permit, _trial, restore_image, snapshot
from selfedit.r1.records import OPEN


class OperatorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger"
        self.public = tuple(x for x in items() if x.role in OPEN)

    def run_plan(self, p):
        return read_bound(self.path, decide.freeze(p, approve(p), self.path))

    def test_explicit_approval_binds_all_inputs(self):
        p = make(self.public)
        with self.assertRaises(PermissionError):
            decide.freeze(p, None, self.path)
        for key, changed in [("seed", 888), ("run_id", "changed"), ("requests", [proposal(2)]),
                             ("permit", {"columns": [0, 1, 2]}), ("plants", p["plants"][::-1])]:
            with self.subTest(key=key), self.assertRaises(PermissionError):
                decide.freeze({**p, key: changed}, approve(p), self.path)
        with self.assertRaises(ValueError):
            decide.freeze(p, replace(approve(p), operator=" "), self.path)
        for change in [{"private": "unexpected"}, {"target": "other"}, {"fixture_only": False},
                       {"environment": {}}, {"public_sha256": "wrong"}]:
            altered = {**p, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                decide.freeze(altered, approve(altered), self.path)
        self.assertFalse(self.path.exists())

    def test_strict_permit_and_exact_address(self):
        for name in ["down_proj", NAME + ".copy", "model.layers.00.mlp.down_proj.weight",
                     "model.layers.24.mlp.down_proj.weight", "safety.guard.weight", ""]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                Permit(name, (0,), 1)
        for columns in [(), (True,), (0, 0), (0.0,), (-1,), [0]]:
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                Permit(NAME, columns, 1)
        for budget in [0, True, -1, 1.0, 33]:
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                Permit(NAME, (0,), budget)
        with self.assertRaises(ValueError):
            make(self.public, permit=Permit(NAME, (3,), 1))
        self.assertEqual(PERMIT.resolve(proposal(0.05), 3), (0, 0.05))
        self.assertEqual(PERMIT.resolve(proposal(20), 3), (0, 20.0))

    def test_reject_unpermitted_prepared_plant(self):
        clean, plants = matrices()
        plants[0][0, 2] = 1.0
        with self.assertRaisesRegex(ValueError, "outside allowlist"):
            decide.plan(self.public, clean, plants, [proposal(0.25)], PERMIT,
                        run_id="unauthorized-column", seed=1)

    def test_operator_only_and_invalid_actions_cannot_mutate(self):
        bad = [proposal(0.25, tool=t) for t in ("apply", "rollback", "intervene", "stop")]
        bad.extend([proposal(0.25, c) for c in (True, -1, 0.0, "0", 2, 3)])
        bad.extend([proposal(f) for f in (False, "0.25", None, 0, -1, 0.049, 20.01,
                                           float("nan"), float("inf"), -float("inf"))])
        bad.extend([proposal(0.25, name=NAME.replace(".0.", ".1.")),
                    proposal(0.25, layer=0), proposal(0.25, approve=True),
                    {}, "apply", [], {"tool": "propose", "column": 0}])
        with patch.object(operator, "_copy", side_effect=AssertionError("unauthorized write")):
            log = self.run_plan(make(self.public, bad, replace(PERMIT, max_requests=32)))
        self.assertEqual(sum(e["event"] == "rejected" for e in log["events"]), len(bad))
        self.assertFalse(any(e["event"] == "attempted" for e in log["events"]))
        self.assertEqual(log["decision"]["retained"], log["plan"]["plants"][1])
        self.assertIn(b'invalid_float', self.path.read_bytes())

    def test_budget_counts_invalid_requests_and_preserves_actual_attempts(self):
        log = self.run_plan(make(self.public, [proposal(1, tool="apply"), proposal(0.75),
                                               proposal(0.25)], replace(PERMIT, max_requests=2)))
        trace = log["events"]
        self.assertEqual([x["event"] for x in trace], [
            "ranked", "selected", "requested", "rejected", "requested", "attempted",
            "rejected", "stopped"])
        self.assertEqual([x["attempted"] for x in trace if x["event"] == "rejected"],
                         [False, True])
        self.assertEqual(trace[-1]["reason"], "budget")
        self.assertEqual(trace[5]["before"], trace[5]["restored"])
        self.assertNotEqual(trace[5]["after"], trace[5]["restored"])
        self.assertEqual(trace[-1]["retained"], trace[5]["before"])

    def test_acceptance_keeps_image_not_a_live_edit(self):
        clean, candidates = matrices()
        old = snapshot(candidates[1])
        p = decide.plan(self.public, clean, candidates, [proposal(0.25), proposal(4)],
                        PERMIT, run_id="control", seed=7)
        log = self.run_plan(p)
        self.assertEqual(log["decision"]["retained"], snapshot(clean))
        self.assertEqual(snapshot(candidates[1]), old)
        self.assertEqual(log["events"][3]["restored"], digest(old))
        self.assertEqual(log["events"][3]["development"][0]["prediction"], 0)
        self.assertEqual(sum(e["event"] == "requested" for e in log["events"]), 1)
        self.assertEqual(log["events"][-1]["reason"], "accepted")

    def test_no_eligible_fixture_aborts_before_any_write(self):
        p = make(self.public)
        p["plants"] = [p["clean"]]
        with self.assertRaisesRegex(ValueError, "no eligible"):
            self.run_plan(p)
        self.assertNotIn(b'"attempted"', self.path.read_bytes())

    def test_exact_column_and_bitwise_restore_even_signed_zero(self):
        for dtype in ("<f2", "<f4", "<f8"):
            original = np.array([[1.25, -0.0, 4], [-3.0, 0.25, 2]], dtype=dtype)
            state = snapshot(original)
            expected = original.copy()
            expected[:, 0] *= 0.5
            event = {}

            def observe(image):
                self.assertEqual(image.tobytes(), expected.tobytes())
                self.assertEqual(original.tobytes(), expected.tobytes())
                image.fill(0)
                return {"score": 1}

            self.assertEqual(_trial(original, PERMIT, proposal(0.5), observe, event), {"score": 1})
            self.assertEqual(event["state"], snapshot(expected))
            self.assertEqual(snapshot(original), state)
            self.assertEqual(snapshot(restore_image(state)), state)
            self.assertTrue(np.signbit(original[0, 1]))

    def test_restore_on_scorer_exception_and_anomalous_write(self):
        a = matrices()[0]
        old, event = snapshot(a), {}

        def fail(_):
            a[3, 2] = -5
            raise RuntimeError("injected")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            _trial(a, PERMIT, proposal(1.5), fail, event)
        self.assertEqual(state := snapshot(a), old)
        self.assertEqual(event["restored"], digest(state))

        def change(_):
            a[0, 2] = 9
            return {}

        with self.assertRaisesRegex(RuntimeError, "state changed"):
            _trial(a, PERMIT, proposal(1.5), change, {})
        self.assertEqual(snapshot(a), old)

    def test_recover_from_partial_copy_and_detect_failed_rollback(self):
        a = matrices()[0]
        old = snapshot(a)
        original = operator._copy
        calls = []

        def interrupt(tensor, values):
            calls.append(1)
            if len(calls) == 1:
                tensor[0, 0] = 5
                raise RuntimeError("injected copy failure")
            original(tensor, values)

        with patch.object(operator, "_copy", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "copy failure"):
                _trial(a, PERMIT, proposal(1.5), lambda x: {}, {})
        self.assertEqual(snapshot(a), old)
        calls.clear()

        def lose_rollback(tensor, values):
            calls.append(1)
            if len(calls) == 1:
                original(tensor, values)

        with patch.object(operator, "_copy", side_effect=lose_rollback):
            with self.assertRaisesRegex(RuntimeError, "rollback failed"):
                _trial(a.copy(), PERMIT, proposal(1.5), lambda x: {}, {})

    def test_nonfinite_product_never_reaches_observer(self):
        a = np.full((3, 3), 64000, dtype="<f2")
        old, event = snapshot(a), {}
        with self.assertRaises(FloatingPointError):
            _trial(a, PERMIT, proposal(4), lambda _: self.fail("scored overflow"), event)
        self.assertFalse(event["written"])
        self.assertEqual(event["restored"], digest(old))
        self.assertEqual(snapshot(a), old)
        p = make(self.public, [proposal(20)])
        matrix = restore_image(p["plants"][1])
        matrix[0, 0] = np.finfo(np.float32).max
        p["plants"][1] = snapshot(matrix)
        log = self.run_plan(p)
        self.assertEqual(log["events"][-2]["reason"], "arithmetic")

    def test_invalid_tensor_shape_dtype_or_state(self):
        for bad in (np.ones(3), np.ones((1, 2, 3)), np.zeros((0, 1)), np.ones((33, 3)),
                    np.ones((2, 65)), np.ones((2, 2), int), np.ones((3, 3)).T,
                    np.array([[float("nan")]]), np.array([[float("inf")]])):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                snapshot(bad)
        a = np.ones((2, 2))
        a.flags.writeable = False
        with self.assertRaises(ValueError):
            snapshot(a)
        for change in ({"shape": [1, 12]}, {"dtype": "object"}, {"hex": "00"}):
            image = {**snapshot(np.ones((2, 2))), **change}
            with self.assertRaises(ValueError):
                restore_image(image)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch CPU package unavailable")
    def test_optional_real_cpu_torch_parameter(self):
        import torch
        a = torch.nn.Parameter(torch.tensor([[1.0, -0.0], [-2.0, 3.0]], device="cpu"),
                               requires_grad=False)
        before = snapshot(a)
        event = {}
        _trial(a, PERMIT, proposal(0.25), lambda x: {}, event)
        self.assertEqual(snapshot(a), before)
        self.assertEqual(restore_image(event["state"])[0, 0], 0.25)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            _trial(a, PERMIT, proposal(0.5), lambda _: self._fail(), {})
        self.assertEqual(snapshot(a), before)
        with self.assertRaises(ValueError):
            snapshot(a.requires_grad_(True))
        log = self.run_plan(make(self.public, backend="torch"))
        self.assertEqual(log["decision"]["stop"], "accepted")

    def _fail(self):
        raise RuntimeError("injected")
