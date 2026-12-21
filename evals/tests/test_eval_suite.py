"""Unit and end-to-end tests for the standardized eval/ suite."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from evals.backends import MockBackend, OpenAIBackend
from evals.compare_runs import format_icml_latex_rows
from evals.prepare_benchmarks import verify_manifest
from evals.run_eval import main as run_eval_main
from evals.runners.gpqa import load_gpqa_items, run_gpqa
from evals.runners.gsm8k import load_gsm8k_items, run_gsm8k
from evals.runners.terminal_bench import (
    build_harbor_command,
    extract_bash_command,
    load_terminal_bench_tasks,
    run_terminal_bench,
)
from evals.scoring import (
    compare_eval_runs,
    extract_gpqa_answer,
    extract_gsm8k_answer,
    gsm8k_exact_match,
    normalize_number,
)


class EvalSuiteTests(unittest.TestCase):
    def test_frozen_manifest_integrity(self) -> None:
        checks = verify_manifest()
        self.assertEqual(
            set(checks.keys()),
            {"gpqa_diamond", "gpqa_diamond_lite", "gsm8k_lite", "terminal_bench_lite"},
        )
        self.assertTrue(all(checks.values()), f"Manifest check failed: {checks}")

        gpqa_lite, _ = load_gpqa_items("lite")
        gpqa_full, _ = load_gpqa_items("full")
        gsm_lite, _ = load_gsm8k_items("lite")
        tb_tasks, _ = load_terminal_bench_tasks()

        self.assertEqual(len(gpqa_lite), 50)
        self.assertEqual(len(gpqa_full), 198)
        self.assertEqual(len(gsm_lite), 100)
        self.assertEqual(len(tb_tasks), 10)
        self.assertTrue(all(r["answer"] in {"A", "B", "C", "D"} for r in gpqa_full))
        self.assertTrue(all(normalize_number(r["answer"]) is not None for r in gsm_lite))

    def test_gpqa_answer_extraction(self) -> None:
        self.assertEqual(extract_gpqa_answer("Work...\nFinal Answer: C"), "C")
        self.assertEqual(extract_gpqa_answer("Therefore the correct answer is (b)."), "B")
        self.assertEqual(extract_gpqa_answer(r"Thus \boxed{D}"), "D")
        self.assertEqual(extract_gpqa_answer("A"), "A")
        self.assertIsNone(extract_gpqa_answer("I am not sure about this."))

    def test_gsm8k_answer_extraction_and_matching(self) -> None:
        self.assertEqual(extract_gsm8k_answer("16 - 3 - 4 = 9, 9*2 = 18\n#### 18"), "18")
        self.assertEqual(extract_gsm8k_answer(r"Result is \boxed{$1,250.00}"), "1250")
        self.assertEqual(extract_gsm8k_answer("Final Answer: 3/4"), "0.75")
        self.assertTrue(gsm8k_exact_match("1,000.0", "1000"))
        self.assertTrue(gsm8k_exact_match("-0.0", "0"))
        self.assertFalse(gsm8k_exact_match(None, "42"))
        self.assertFalse(gsm8k_exact_match("41", "42"))

    def test_terminal_bench_helpers_and_dry_run(self) -> None:
        cmd = extract_bash_command("Inspect files:\n```bash\nls -la /app\n```")
        self.assertEqual(cmd, "ls -la /app")
        self.assertIsNone(extract_bash_command("DONE"))

        harbor_cmd = build_harbor_command(Path("/tmp/tb"), model="openai/qwen3.5-4b")
        self.assertIn("harbor", harbor_cmd)
        self.assertIn("/tmp/tb", harbor_cmd)

        backend = MockBackend()
        res = run_terminal_bench(backend, tb_runner="dry-run", limit=3)
        self.assertEqual(res["summary"]["n"], 3)
        self.assertEqual(res["runner"], "dry-run")

    def test_cli_end_to_end_and_paired_flip_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_out = Path(tmp) / "base.json"
            cand_out = Path(tmp) / "cand.json"

            rc1 = run_eval_main(
                [
                    "--backend",
                    "mock",
                    "--mock-mode",
                    "constant",
                    "--benchmarks",
                    "gpqa,gsm8k,terminal-bench",
                    "--tb-runner",
                    "dry-run",
                    "--limit",
                    "6",
                    "--out",
                    str(base_out),
                ]
            )
            rc2 = run_eval_main(
                [
                    "--backend",
                    "mock",
                    "--mock-mode",
                    "cycle",
                    "--benchmarks",
                    "gpqa,gsm8k,terminal-bench",
                    "--tb-runner",
                    "dry-run",
                    "--limit",
                    "6",
                    "--out",
                    str(cand_out),
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            base = json.loads(base_out.read_text(encoding="utf-8"))
            cand = json.loads(cand_out.read_text(encoding="utf-8"))
            diff = compare_eval_runs(base, cand)
            self.assertEqual(diff["benchmarks"]["gpqa"]["n_paired"], 6)
            self.assertEqual(diff["benchmarks"]["gsm8k"]["n_paired"], 6)
            self.assertEqual(diff["overall"]["n_paired"], 18)

            latex = format_icml_latex_rows(diff)
            self.assertIn(r"\toprule", latex)
            self.assertIn(r"\bottomrule", latex)

    def test_openai_backend_against_local_http_server(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": "Reasoning.\nFinal Answer: D\n#### 42"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = OpenAIBackend(model="test-local", base_url=f"http://127.0.0.1:{port}/v1")
            gpqa_res = run_gpqa(backend, preset="lite", limit=2)
            gsm_res = run_gsm8k(backend, preset="lite", limit=2)
            self.assertEqual(gpqa_res["summary"]["n"], 2)
            self.assertEqual(gpqa_res["items"][0]["predicted"], "D")
            self.assertEqual(gsm_res["summary"]["n"], 2)
            self.assertEqual(gsm_res["items"][0]["predicted"], "42")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
