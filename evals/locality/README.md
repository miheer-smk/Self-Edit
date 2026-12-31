# Locality and generalization test cases

**Owner:** Fatuma ([@Fatumayattani](https://github.com/Fatumayattani))

These cases check two things about a weight repair. Does it hold beyond the prompts used to find it? Does it leave everything else alone?

## Cases

1,800 generated prompts, 200 per family, each with one exact answer.

| Family | Tests |
| --- | --- |
| `target` | Two-digit addition, the skill as seen during repair |
| `reworded` | Generalization: same sums, unseen wording |
| `new_numbers` | Generalization: same wording, unseen number pairs |
| `three_digit` | Generalization: harder range |
| `number_words` | Generalization: numbers written as words |
| `subtraction`, `multiplication` | Near locality |
| `copy_last_word`, `first_word` | Far locality |

An editor under test may see `target` prompts only.

## Scoring

Each prompt runs on the clean, faulty and repaired model. Prompts the clean model gets wrong are not counted.

- **Recovery:** of the prompts the fault broke, how many the repair fixed.
- **Preservation:** of the prompts the fault left working, how many still work after the repair.
- A family with fewer than 30 countable prompts is marked not testable for that measure.

`run_locality.py` plants four faults in `mlp.down_proj`. It scores a median/MAD repair, which rescales one whole layer, and a random edit of equal size. After each fault it restores the clean weights and checks their hash. The `exact_undo` scores reuse the clean model's answers, so they are 100% by construction.

## Run

Run these from `evals/locality/`. The tests need only the standard library. The answer-checker test skips without PyTorch.

```sh
python3 -m unittest
python3 locality_cases.py --out locality_cases.jsonl
```

The model run needs `torch` and `transformers`. The full run took about 8 minutes on a Colab T4.

```sh
python3 run_locality.py --limit 20 --out quick.json
python3 run_locality.py --out results.json
python3 plot_results.py results.json chart.png   # needs matplotlib
```

## Results

- [2026-12-30, Qwen2.5-0.5B-Instruct](results/2026-12-30-qwen2.5-0.5b/README.md)

## Next steps

1. Add a column-aware baseline, because the current one can only rescale a whole layer.
2. Add harder faults: suppressed columns, more layers and more random seeds.
3. Add at least 30 varied healthy models, to measure how often a repair edits a model that has no fault.
4. Agree on what counts as a successful repair before scoring model-written repairs.
5. Score the blind fault repair pilot (V2) on these cases, then repeat on larger models.
