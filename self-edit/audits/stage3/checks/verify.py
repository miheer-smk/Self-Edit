"""From a Stage 3 source root run python -B /path/to/checks/verify.py. No models."""
import ast
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
root = Path.cwd()
sys.path.insert(0, str(root))
import numpy as np

if sys.flags.optimize:
    raise RuntimeError("do not disable verification assertions")
print("Python", sys.version, "NumPy", np.__version__)
print("Torch import available:", find_spec("torch") is not None)
print("Synthetic tests only. CUDA hidden and HF offline.")
frozen = Path("docs/r1_historical_source.json").read_bytes()
assert hashlib.sha256(frozen).hexdigest() == "b4755018f5fa9879a3a1c04e37fe19188e97b004fe9f39bdd472fc41ab5f53ac"
files = [f for f in json.loads(frozen)["entries"] if "file" in f]
assert len(files) == 20
for entry in files:
    path = Path(entry["file"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
print("PASS 20 original files vs R1 historical inventory")
paths = [p for base in ("selfedit/r1", "selfedit/inspection", "tests/r1", "tests/inspection")
         for p in sorted(Path(base).glob("*.py"))]
for path in paths:
    code = path.read_bytes()
    tree = ast.parse(code)
    compile(code, str(path), "exec")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(x.name for x in node.names)
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not any(n.split(".")[0] in {"transformers", "huggingface_hub", "openai", "requests"}
                   or n.startswith(("selfedit.hf_subject", "selfedit.run", "selfedit.toolbox",
                                    "selfedit.programme")) for n in names), path
    if path.parent == Path("selfedit/inspection"):
        assert names <= {"__future__", "dataclasses", "numpy", "collections.abc", "typing",
                         "math", "re", "catalog", "routing"}, names
    if str(path) == "selfedit/r1/final.py":
        assert not any(n.endswith("decide") for n in names)
        assert not any(isinstance(n, ast.Name) and n.id in {"_trial", "_decisions"}
                       for n in ast.walk(tree))
print("PASS parse, compile and static import checks on", len(paths), "Python files")
suite = unittest.TestSuite(unittest.TestLoader().discover(folder)
                          for folder in ("tests/r1", "tests/inspection"))
assert suite.countTestCases() == 51
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
print("Ran", result.testsRun, "passed", result.testsRun - len(result.skipped)
      - len(result.errors) - len(result.failures), "skipped", len(result.skipped),
      "failures", len(result.failures), "errors", len(result.errors))
if not result.wasSuccessful() or any("test_optional_real_cpu_torch_parameter" not in str(t)
                                     for t, _ in result.skipped):
    sys.exit(1)
