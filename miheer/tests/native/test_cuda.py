"""Disposable CUDA parameters only. No model loader or checkpoint access."""
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from selfedit.r1.decide import Approval
from selfedit.r1.evidence import digest, read_bound
from selfedit.r1.operator import Permit
from selfedit.native import transaction as tx
from selfedit.native.protocol import reference, replay

torch = None
if importlib.util.find_spec("torch") is not None:
    import torch

NAME = "model.layers.0.mlp.down_proj.weight"
PERMIT = Permit(NAME, (1,), 1)


def request(factor=0.5):
    return {"tool": "propose", "column": 1, "name": NAME, "factor": factor}


def approve(binding):
    return Approval("disposable-operator", "G4-CUDA-test", digest(binding.plan))


def module_with(param):
    root = torch.nn.Module()
    node = root
    for name in NAME.split(".")[:-1]:
        child = torch.nn.Module()
        node.add_module(name, child)
        node = child
    node.register_parameter("weight", param)
    return root


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "native CUDA required")
class DisposableCUDA(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("native CUDA BF16 required")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "one"
        self.t = torch.nn.Parameter(torch.tensor(
            [[1., -0., 3.], [-0., 1., 0.], [7., 1.0078125, -1.], [4., -3.25, 2.]],
            device="cuda:0", dtype=torch.bfloat16), requires_grad=False)
        self.root = module_with(self.t)
        self.raw = tx._bytes(self.t)

    def bind(self, factor=.5):
        return tx.fixture(self.root, PERMIT, request(factor))

    def test_exact_rounding_signed_zero_and_public_replay(self):
        for i, factor in enumerate((1.00390625, .5, 1.1)):
            with self.subTest(factor=factor):
                b = self.bind(factor)
                out = self.folder.with_name(str(i))
                expected = reference(self.raw, (4, 3), 1, factor)

                def observe():
                    self.assertEqual(tx._bytes(self.t), expected)
                    self.assertEqual(expected[2:4], b"\x00\x80")
                    return True

                with patch.object(tx.torch_api().cuda, "synchronize",
                                  wraps=torch.cuda.synchronize) as sync:
                    sha = tx._run(b, approve(b), out, observe)
                    self.assertGreaterEqual(sync.call_count, 4)
                self.assertEqual(tx._bytes(self.t), self.raw)
                self.assertEqual(replay(out / "terminal.json", sha, approve(b), self.raw), "accepted")

    def test_rejection_and_one_shot(self):
        b = self.bind()
        sha = tx._run(b, approve(b), self.folder, lambda: False)
        self.assertEqual(replay(self.folder / "terminal.json", sha, approve(b), self.raw), "rejected")
        self.assertEqual(tx._bytes(self.t), self.raw)
        with self.assertRaises(RuntimeError):
            tx._run(b, approve(b), self.folder.with_name("reuse"), lambda: True)

    def test_denial_before_write(self):
        b = self.bind()
        for bad in (None, replace(approve(b), plan_sha256="0" * 64)):
            with self.assertRaises(PermissionError):
                tx._run(b, bad, self.folder, lambda: True)
        for req in (dict(request(), column=2), dict(request(), name="lm_head.weight"),
                    request(float("inf")), request(float("nan")), request(21)):
            with self.assertRaises(ValueError):
                tx.fixture(self.root, PERMIT, req)
        self.assertFalse(self.folder.exists())
        self.assertEqual(tx._bytes(self.t), self.raw)

    def test_no_aliases_parameters_or_buffers(self):
        self.root.register_parameter("other", self.t)
        with self.assertRaises(ValueError):
            self.bind()
        del self.root.other
        self.root.register_parameter("other", torch.nn.Parameter(self.t.detach(), requires_grad=False))
        with self.assertRaises(ValueError):
            self.bind()
        del self.root.other
        b = self.bind()
        self.root.register_buffer("slice", self.t.detach()[:, :1])
        with self.assertRaises(ValueError):
            tx._run(b, approve(b), self.folder, lambda: True)
        self.assertEqual(tx._bytes(self.t), self.raw)

    def test_replacement_and_storage_rebinding(self):
        for i in range(3):
            with self.subTest(case=i):
                b = self.bind()
                if i == 0:
                    self.root.model.layers.get_submodule("0").mlp.down_proj.weight = (
                        torch.nn.Parameter(self.t.clone(), requires_grad=False))
                elif i == 1:
                    self.t.set_(self.t.clone())
                else:
                    self.t[0, 0] = 2.
                with self.assertRaises(ValueError):
                    tx._run(b, approve(b), self.folder, lambda: True)
                self.t = torch.nn.Parameter(self.t.clone(), requires_grad=False)
                self.root = module_with(self.t)

    def test_device_dtype_grad_stride_storage_and_shape_guards(self):
        for bad in (self.t.cpu(), self.t.float(), self.t.half(), self.t.t(), self.t[1:],
                    self.t[:2], self.t[:, :2], self.t.reshape(-1), self.t.repeat(10, 1),
                    self.t.clone().fill_(float("inf")), self.t.clone().fill_(float("nan"))):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                tx.fixture(module_with(torch.nn.Parameter(bad, requires_grad=False)), PERMIT, request())
        with self.assertRaises(ValueError):
            tx.fixture(module_with(torch.nn.Parameter(self.t.clone())), PERMIT, request())

    def test_nonfinite_candidate_never_written(self):
        self.t[1, 1] = torch.finfo(torch.bfloat16).max
        before = tx._bytes(self.t)
        b = self.bind(2.)
        with patch.object(tx, "_write", side_effect=AssertionError), self.assertRaises(FloatingPointError):
            tx._run(b, approve(b), self.folder, lambda: self.fail("observer called"))
        self.assertEqual(tx._bytes(self.t), before)
        self.assert_aborted()

    def assert_aborted(self):
        import json
        path = self.folder / "terminal.json"
        sha = digest(json.loads(path.read_bytes()))
        data = read_bound(path, sha)
        self.assertEqual(data["status"], "aborted")
        self.assertNotIn("accepted", [e["event"] for e in data["events"]])

    def test_partial_write_exception(self):
        b = self.bind()

        def partial(target, column, values):
            target[:2, column].copy_(values[:2])
            raise OSError("injected partial copy")

        with patch.object(tx, "_write", partial), self.assertRaisesRegex(OSError, "partial"):
            tx._run(b, approve(b), self.folder, lambda: self.fail("observer called"))
        self.assertEqual(tx._bytes(self.t), self.raw)
        self.assert_aborted()

    def test_callback_exception_and_cross_column_change(self):
        def fail():
            raise KeyboardInterrupt

        def drift():
            self.t[0, 2] = 9
            return True

        for i, (callback, exc) in enumerate(((fail, KeyboardInterrupt), (drift, RuntimeError))):
            b = self.bind()
            self.folder = self.folder.with_name(str(i))
            with self.assertRaises(exc):
                tx._run(b, approve(b), self.folder, callback)
            self.assertEqual(tx._bytes(self.t), self.raw)
            self.assert_aborted()

    def test_sync_failure_after_write(self):
        b = self.bind()
        write = tx._write
        armed = False

        def trigger(*args):
            nonlocal armed
            write(*args)
            armed = True

        sync = tx._sync

        def once(device):
            nonlocal armed
            if armed:
                armed = False
                raise RuntimeError("sync fault")
            sync(device)

        with patch.object(tx, "_write", trigger), patch.object(tx, "_sync", once), \
                self.assertRaisesRegex(RuntimeError, "sync fault"):
            tx._run(b, approve(b), self.folder, lambda: True)
        self.assertEqual(tx._bytes(self.t), self.raw)
        self.assert_aborted()

    def test_partial_restore_retried_and_aborted(self):
        b = self.bind()
        restore = tx._restore

        def fail_once(tensor, original):
            tensor[:2].copy_(original[:2])
            raise RuntimeError("interrupted restore")

        with patch.object(tx, "_restore", side_effect=fail_once), \
                self.assertRaisesRegex(RuntimeError, "restore"):
            tx._run(b, approve(b), self.folder, lambda: True)
        self.assertIs(tx._restore, restore)
        self.assertEqual(tx._bytes(self.t), self.raw)
        self.assert_aborted()

    def test_unverified_rollback_quarantines_process(self):
        b = self.bind()
        other = self.bind()
        # This isolated test deliberately disables both restoration paths.
        with patch.object(tx, "_poisoned", False), patch.object(tx, "_restore", return_value=None), \
                patch.object(tx, "_rescue", return_value=None):
            with self.assertRaises(tx.RollbackError):
                tx._run(b, approve(b), self.folder, lambda: True)
            self.assertTrue(tx._poisoned)
            with self.assertRaises(tx.RollbackError):
                tx._run(other, approve(other), self.folder.with_name("blocked"), lambda: True)
        self.assert_aborted()
