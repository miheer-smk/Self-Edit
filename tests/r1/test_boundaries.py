"""Separation, one-shot release, deterministic scoring and evidence checks."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fixture import approve, items, make, proposal
from selfedit.r1 import decide, evidence, final
from selfedit.r1.records import (CLOSED, OPEN, decode, document, load_public,
                                 measure_choices, prepare, validate)

ROOT = Path(__file__).resolve().parents[2]


def child(cwd, code, *args):
    # Independent CPython, no user site or ambient PYTHONPATH, no model access.
    env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    bootstrap = "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));" + code
    result = subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap, str(ROOT), *args],
                            cwd=cwd, env=env, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout.strip()


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def bundle(self, label="one", flip=False):
        base = self.root / label
        pub, secret = prepare(items(flip), base)
        p = make(load_public(base / "public/items.json", pub))
        ledger = base / "public/frozen.json"
        sha = decide.freeze(p, approve(p), ledger)
        return ledger, sha, base / "private", secret

    def test_group_template_text_predicate_and_id_leakage(self):
        data = items()
        variants = [
            {"groups": ("  FAMILY-0 ",)}, {"groups": ("new", "TEMPLATE-DIAGNOSTIC")},
            {"text": "Ａrtificial   INPUT 0 "}, {"key": "ID-0"},
            {"row": 0, "column": 0, "cutoff": 0.5},
        ]
        for changes in variants:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(data[:-1] + (replace(data[-1], **changes),), OPEN + CLOSED)
        with self.assertRaises(ValueError):
            replace(data[0], groups=())
        with self.assertRaises(ValueError):
            validate(data[:-1], OPEN + CLOSED)
        with self.assertRaises(ValueError):
            decode(document(data), OPEN)
        with self.assertRaises(ValueError):
            make(data)

    def test_public_partition_and_order_are_fixed(self):
        one = prepare(items(), self.root / "a")
        two = prepare(tuple(reversed(items())), self.root / "b")
        self.assertEqual(one, two)
        path = self.root / "a/public/items.json"
        self.assertEqual(len(load_public(path, one[0])), 5)
        self.assertNotIn("id-5", path.read_text())
        with self.assertRaises(ValueError):
            load_public(path, "0" * 64)
        with self.assertRaises(FileExistsError):
            prepare(items(), self.root / "a")

    def test_private_substitution_in_fresh_processes(self):
        ledgers, outputs = [], []
        for index in range(2):
            base = self.root / str(index)
            pub, secret = prepare(items(bool(index)), base)
            # No private files exist in the decision process's working directory.
            public, vault = base / "public", self.root / f"custodian-{index}"
            (base / "private").rename(vault)
            sha = child(public, "runpy.run_path(sys.argv.pop(1),run_name='__main__')",
                        str(ROOT / "tests/r1/fixture.py"), pub)
            path = public / "frozen.json"
            ledger = evidence.read_bound(path, sha)
            ledgers.append(path.read_bytes())
            self.assertEqual(ledger["decision"]["selected"], 1)
            self.assertEqual([e["event"] for e in ledger["events"]],
                             ["ranked", "selected", "requested", "attempted", "rejected",
                              "requested", "attempted", "accepted", "stopped"])
            self.assertNotIn(secret.encode(), path.read_bytes())
            self.assertNotIn(b"artificial input 5", path.read_bytes())
            out_sha = child(vault, "runpy.run_module('selfedit.r1.final',run_name='__main__')",
                            str(path), sha, str(vault), secret, "synthetic-release")
            report = evidence.read_bound(vault / "report.json", out_sha)
            self.assertEqual(report["ledger_sha256"], sha)
            outputs.append(report["scores"])
            self.assertEqual(ledgers[-1], path.read_bytes())
        self.assertEqual(ledgers[0], ledgers[1])
        self.assertNotEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0]["sealed"]["retained"]["correct"], 2)
        self.assertEqual(outputs[1]["sealed"]["retained"]["correct"], 0)
        self.assertEqual(outputs[0]["guard"]["retained"]["correct"], 1)
        self.assertEqual(outputs[1]["guard"]["retained"]["correct"], 0)

    def test_public_positive_control_changes_decision(self):
        public = tuple(x for x in items() if x.role in OPEN)
        changed = tuple(replace(x, label=1) if x.key == "id-3" else x for x in public)
        runs = []
        for i, panel in enumerate((public, changed)):
            p = make(panel)
            path = self.root / str(i)
            runs.append(evidence.read_bound(path, decide.freeze(p, approve(p), path)))
        self.assertEqual(runs[0]["decision"]["stop"], "accepted")
        self.assertEqual(runs[1]["decision"]["stop"], "exhausted")
        self.assertEqual(runs[0]["events"][0], runs[1]["events"][0])
        self.assertNotEqual(runs[0]["decision"]["retained"], runs[1]["decision"]["retained"])

    def test_public_replay_rejects_rewritten_event_before_opening(self):
        path, sha, private, secret = self.bundle()
        original = evidence.read_bound(path, sha)
        for i in range(len(original["events"])):
            corrupted = copy.deepcopy(original)
            corrupted["events"][i].pop("event")
            target = self.root / f"changed-{i}"
            new_sha = evidence.publish(target, corrupted)
            with self.subTest(i=i), self.assertRaises(ValueError):
                final.release(target, new_sha, private, secret, "review")
        for field in ("development", "request", "scores"):
            changed = copy.deepcopy(original)
            e = changed["events"]
            if field == "development":
                e[3]["development"][0]["prediction"] ^= 1
            elif field == "request":
                e[2]["request"]["factor"] = 0.99
            else:
                e[0]["candidates"][0]["errors"] += 1
            target = self.root / field
            new_sha = evidence.publish(target, changed)
            with self.subTest(field=field), self.assertRaises(ValueError):
                final.release(target, new_sha, private, secret, "review")
        self.assertFalse((private / "opened.json").exists())

    def test_invalid_request_and_budget_replay(self):
        base = self.root / "case"
        pub, secret = prepare(items(), base)
        script = [proposal(1, tool="apply"), proposal(float("inf")), proposal(0.8),
                  proposal(0.7), proposal(0.25)]
        p = make(load_public(base / "public/items.json", pub), script)
        path = base / "public/ledger"
        sha = decide.freeze(p, approve(p), path)
        private = base / "private"
        result = final.release(path, sha, private, secret, "review")
        report = evidence.read_bound(private / "report.json", result)
        self.assertEqual(set(report["scores"]["sealed"]), {"attempt-3", "attempt-4", "retained"})

    def test_hidden_payload_not_read_until_after_freeze(self):
        path, sha, private, secret = self.bundle()
        with self.assertRaises(ValueError):
            final.release(path, "a" * 64, private, secret, "review")
        self.assertFalse((private / "opened.json").exists())
        with self.assertRaises(ValueError):
            final.release(path, sha, private, "b" * 64, "review")
        self.assertFalse((private / "opened.json").exists())
        out = final.release(path, sha, private, secret, "review")
        original = evidence.read_bound(private / "report.json", out)
        with self.assertRaises(FileExistsError):
            final.release(path, sha, private, secret, "second")
        self.assertEqual(original, evidence.read_bound(private / "report.json", out))

    def test_decision_can_finish_with_private_files_offline(self):
        base = self.root / "bundle"
        pub, secret = prepare(items(), base)
        private = base / "private"
        # Hold these synthetic records in the test custodian only. The worker
        # receives a fresh process and no private files exist during its call.
        offline = {f.name: f.read_bytes() for f in private.iterdir()}
        for f in private.iterdir():
            f.chmod(0o600)
            f.unlink()
        private.rmdir()
        ledger_sha = child(base / "public",
                           "runpy.run_path(sys.argv.pop(1),run_name='__main__')",
                           str(ROOT / "tests/r1/fixture.py"), pub)
        self.assertFalse(private.exists())
        private.mkdir()
        for name, data in offline.items():
            (private / name).write_bytes(data)
        log = base / "public/frozen.json"
        self.assertEqual(evidence.read_bound(log, ledger_sha)["decision"]["stop"], "accepted")
        report_sha = final.release(log, ledger_sha, private, secret, "fixture-release")
        self.assertEqual(evidence.read_bound(private / "report.json", report_sha)["ledger_sha256"],
                         ledger_sha)

    def test_hidden_byte_tamper_fails_closed(self):
        path, sha, private, secret = self.bundle()
        hidden = private / "items.json"
        hidden.chmod(0o600)
        hidden.write_bytes(hidden.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            final.release(path, sha, private, secret, "review")
        self.assertTrue((private / "opened.json").exists())
        self.assertFalse((private / "report.json").exists())
        with self.assertRaises(FileExistsError):
            final.release(path, sha, private, secret, "second")

    def test_bad_or_unfinished_ledger_and_wrong_split(self):
        path, sha, private, secret = self.bundle()
        ledger = evidence.read_bound(path, sha)
        for key in ("aborted", "truncated", "rollback", "tampered_plan", "state"):
            bad = copy.deepcopy(ledger)
            if key == "aborted":
                bad["status"] = "aborted"
            elif key == "truncated":
                bad["events"].pop()
            elif key == "rollback":
                bad["events"][3]["restored"] = "broken"
            elif key == "tampered_plan":
                bad["plan"]["seed"] += 1
            else:
                bad["events"][3]["state"]["hex"] = "00"
            other = self.root / key
            altered = evidence.publish(other, bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                final.release(other, altered, private, secret, "review")
        data = items()
        other = self.root / "different"
        _, wrong = prepare((replace(data[0], text="different"),) + data[1:], other)
        with self.assertRaises(ValueError):
            final.release(path, sha, other / "private", wrong, "review")
        self.assertFalse((private / "opened.json").exists())
        self.assertFalse((other / "private/opened.json").exists())

    def test_rejected_outcome_remains_observable_and_no_damage_is_null(self):
        base = self.root / "case"
        pub, secret = prepare(items(), base)
        p = make(load_public(base / "public/items.json", pub), [proposal(0.75)])
        path = base / "public/ledger"
        sha = decide.freeze(p, approve(p), path)
        private = base / "private"
        report = evidence.read_bound(private / "report.json",
                                     final.release(path, sha, private, secret, "review"))
        scores = report["scores"]
        self.assertEqual(scores["sealed"]["attempt-1"]["recovery"], 1.0)
        self.assertEqual(scores["sealed"]["retained"]["recovery"], 0.0)
        self.assertEqual(scores["sealed"]["retained"]["damaged"], 1)
        self.assertIsNone(scores["guard"]["retained"]["recovery"])
        self.assertEqual(scores["guard"]["retained"]["stable"], 1)

    def test_free_generation_never_inherits_constrained_choice(self):
        labels = ("A", "B", "C", "D")
        observed = measure_choices(labels, (1, 2, 2, -1), "A")
        self.assertEqual((observed["constrained"], observed["free"]), ("B", "A"))
        for raw, status in [(None, "missing"), ("", "invalid"), ("A or B", "invalid")]:
            record = measure_choices(labels, (0, 1, 2, 3), raw)
            self.assertEqual(record["free_status"], status)
            self.assertIsNone(record["free"])
        self.assertIsNone(measure_choices(labels, None, "A")["constrained"])
        with self.assertRaises(ValueError):
            measure_choices(labels, (1, 2, 3, float("nan")), "A")

    def test_reproducible_source_environment_and_no_overwrite(self):
        a, a_sha, _, _ = self.bundle("a")
        b, b_sha, _, _ = self.bundle("b")
        self.assertEqual(a_sha, b_sha)
        data = evidence.read_bound(a, a_sha)
        env = data["plan"]["environment"]
        self.assertFalse(env["checkpoint_loaded"])
        self.assertEqual(env["device"], "cpu")
        for path in (ROOT / "selfedit/r1").glob("*.py"):
            self.assertEqual(env["source_sha256"][path.name], hashlib.sha256(path.read_bytes()).hexdigest())
        p = data["plan"]
        with self.assertRaises(FileExistsError):
            decide.freeze(p, approve(p), a)
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_abort_log_is_not_an_evaluation_ticket(self):
        base = self.root / "bundle"
        pub, secret = prepare(items(), base)
        p = make(load_public(base / "public/items.json", pub))
        path = base / "failed"
        original = decide.results

        def fail_after_write(matrix, rows):
            if rows[0].role == "development" and matrix[0, 0] < 0.7:
                raise RuntimeError("injected")
            return original(matrix, rows)

        with patch.object(decide, "results", fail_after_write), self.assertRaises(RuntimeError):
            decide.freeze(p, approve(p), path)
        log = json.loads(path.read_bytes())
        self.assertEqual(log["status"], "aborted")
        self.assertEqual(log["events"][-1]["event"], "rejected")
        self.assertEqual(log["events"][-2]["restored"], log["events"][-2]["before"])
        with self.assertRaises(ValueError):
            final.release(path, evidence.digest(log), base / "private", secret, "review")
        self.assertFalse((base / "private/opened.json").exists())


class InventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.dest = self.root / "runs", self.root / "evidence"
        (self.src / "empty").mkdir(parents=True)
        (self.src / "x.json").write_bytes(b"original")
        (self.src / ".info").write_text("old")

    def test_new_copy_and_external_anchor(self):
        sha = evidence.preserve(self.src, self.dest)
        record = self.dest / "inventory.json"
        evidence.verify(self.src, record, sha)
        evidence.verify(self.dest / "files", record, sha)
        self.assertEqual(len(evidence.read_bound(record, sha)["entries"]), 3)
        with self.assertRaises(FileExistsError):
            evidence.preserve(self.src, self.dest)
        with self.assertRaises(ValueError):
            evidence.preserve(self.src, self.src / "invalid")
        with self.assertRaises(ValueError):
            evidence.verify(self.src, record, "0" * 64)
        self.assertEqual((self.src / "x.json").read_bytes(), b"original")

    def test_added_removed_and_changed_bytes(self):
        sha = evidence.preserve(self.src, self.dest)
        rec = self.dest / "inventory.json"
        extra = self.src / "new"
        extra.touch()
        with self.assertRaises(ValueError):
            evidence.verify(self.src, rec, sha)
        extra.unlink()
        target = self.src / "x.json"
        target.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            evidence.verify(self.src, rec, sha)
        target.unlink()
        with self.assertRaises(ValueError):
            evidence.verify(self.src, rec, sha)
        evidence.verify(self.dest / "files", rec, sha)

    def test_reject_links(self):
        link = self.src / "link"
        try:
            link.symlink_to(self.src / "x.json")
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 1314):
                raise
            # Exercise a real NTFS junction without requiring symlink privileges.
            # All names are fixed, relative to this disposable directory.
            subprocess.run([os.environ["COMSPEC"], "/d", "/c", "mklink", "/J",
                            "link", "empty"], cwd=self.src, check=True)
            self.assertTrue(link.is_junction())
            print("Windows link control: native junction plus mocked symlink flag")
        try:
            with self.assertRaisesRegex(ValueError, "links and special files"):
                evidence.preserve(self.src, self.dest)
            self.assertFalse(self.dest.exists())
        finally:
            if link.is_junction():
                link.rmdir()
            else:
                link.unlink()

    def test_symlink_flag_rejected_without_creation_privilege(self):
        # Exercise the symlink-specific branch independently of OS privileges.
        with patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaisesRegex(ValueError, "links and special files"):
                evidence.inventory(self.src)
        self.assertFalse(self.dest.exists())

    def test_reject_unstable_source(self):
        original = evidence.inventory
        with patch.object(evidence, "inventory", side_effect=[original(self.src), {}]):
            with self.assertRaises(ValueError):
                evidence.preserve(self.src, self.dest)
        self.assertFalse((self.dest / "inventory.json").exists())
