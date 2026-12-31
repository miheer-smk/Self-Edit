import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import locality_cases as lc

HERE = Path(__file__).parent
FROZEN_SHA256 = "430db1a8a7adf0af68e4dcbdef4dd269adeede4996f8621a217474904919cc7f"


class LocalityTests(unittest.TestCase):
    def test_cases_and_scorer(self):
        lc.selftest()

    def test_cases_are_frozen(self):
        data = "".join(json.dumps(r) + "\n" for r in lc.build()).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest(), FROZEN_SHA256)

    def test_recorded_results_are_consistent(self):
        for path in HERE.glob("results/*/results.json"):
            for fault in json.loads(path.read_text())["faults"].values():
                for arm in ("exact_undo", "median_mad", "random_edit"):
                    for m in fault[arm].values():
                        self.assertEqual(m["broken"] + m["intact"], m["clean_correct"])
                        self.assertLessEqual(m["fixed"], m["broken"])
                        self.assertLessEqual(m["kept"], m["intact"])
                        self.assertEqual(m["recovery_ci"], lc.wilson(m["fixed"], m["broken"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_answer_checker(self):
        from run_locality import is_correct
        for case in lc.build():
            self.assertTrue(is_correct(case["answer"] + ".", case["answer"]))
        for text, answer, want in [("98 + 92 = 190", "190", True), ("1,678", "1678", True),
                                   ("190.0", "190", True), ("190.5", "190", False), ("-51", "51", False),
                                   ("92-41=51", "51", True), ("", "51", False),
                                   ("The last word is lemon", "lemon", True), ("garden", "lemon", False)]:
            self.assertEqual(is_correct(text, answer), want, text)


if __name__ == "__main__":
    unittest.main()
