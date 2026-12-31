# First run: Qwen2.5-0.5B-Instruct, 30 December 2026

The median/MAD repair fixed over 99% of the prompts broken by whole-layer faults. On a column fault it fixed 58% and broke 80 prompts that still worked.

![Recovery and preservation by fault](chart.png)

The clean model answered 1,249 of 1,800 prompts correctly. The counts below use only those.

| Planted fault | Broken | Fixed by median/MAD | Fixed by random edit | Kept by median/MAD | Kept by random edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 12, ×10 | 1,247 | 1,246 | 0 | 2 of 2 | 0 of 2 |
| Layer 18, 64 columns ×20 | 706 | 412 | 61 | 463 of 543 | 234 of 543 |
| Layer 12, ×2 | 350 | 350 | 86 | 898 of 899 | 653 of 899 |
| Layer 12, ×0.05 | 657 | 654 | 132 | 591 of 592 | 314 of 592 |

On the column fault, recovery was 67% on `target`, 47% on `reworded` and 33% on `number_words`.

The baseline made no edit on the clean model. That is one case, so it does not give a false-edit rate.

## Limits

- One small model, one location per fault and one random seed.
- The median/MAD repair can only rescale a whole layer, so it cannot fully fix a column fault. A column-aware baseline is still needed.
- The clean model is weak on `reworded` (108 of 200) and `number_words` (71 of 200).
- This is a baseline. It does not test model-written repair.
- The model revision and Transformers version were not recorded. PyTorch was 2.14.1+cu130 on a Colab T4, in float32.
