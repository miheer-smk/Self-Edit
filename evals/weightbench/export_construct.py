"""Export a frozen CircuitConfig into a standalone Track-K construct.py script.

The generated script runs inside BenchFlow's offline Docker sandbox using ONLY
`/app/inputs` (`architecture.json`, `tokenizer.json`) and writes a schema-valid
321-tensor BF16 checkpoint to `/app/submission/model.safetensors`.
"""

from __future__ import annotations

import argparse
import json
import pprint
from pathlib import Path


def export_standalone(compiler_path: Path, config_path: Path, output_path: Path):
    source = compiler_path.read_text()
    cfg_dict = json.loads(config_path.read_text())

    # Append a clean standalone __main__ block that constructs from /app/inputs
    footer = f'''

FROZEN_CONFIG = {pprint.pformat(cfg_dict, sort_dicts=True)}


def main():
    inputs = Path("/app/inputs")
    arch = json.loads((inputs / "architecture.json").read_text())
    assert arch["output_tied"], "Expected tied embeddings"
    analyzer = TokenizerAnalyzer(inputs, arch)
    cfg = CircuitConfig(**FROZEN_CONFIG)
    tensors = compile_weights(analyzer, cfg)
    save_safetensors(tensors, Path("/app/submission/model.safetensors"))


if __name__ == "__main__":
    main()
'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(source.rstrip() + "\n" + footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, default=Path("weight_compiler.py"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_standalone(args.compiler, args.config, args.output)
    print(f"Exported standalone Track-K builder to {args.output}")


if __name__ == "__main__":
    main()
