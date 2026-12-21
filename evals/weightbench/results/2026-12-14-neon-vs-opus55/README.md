# Head-to-Head WeightBench: Gemini 4 Neon vs. Claude Opus 5.5

December 14, 2026. Blind, isolated comparison of **Gemini 4 Neon** (`thought_level: high`) and **Claude Opus 5.5** (`effort: high`) constructing all 321 BF16 tensors of `Qwen3.5-0.8B` from zero without training.

## Protocol & Fairness Controls

- **Inputs:** Both models received identical read-only `/app/inputs` (`architecture.json`, `ARCHITECTURE-NOTES.txt`, `text-architecture.py.txt`, `tokenizer.json`, `vocab.json`, `merges.txt`) and the Dec 13 tokenizer-prior baseline (`18.47` dev / `18.46` held-out composite).
- **Zero-training rule:** Both standalone `construct.py` scripts run inside BenchFlow's offline Docker container (`--network none --read-only --cpus 4 --memory 16g`) reading only `/app/inputs` and pass `/app/tools/check_submission.py` (`{"valid": true, "tensors": 321, "bytes": 2013382544}`).
- **Disjoint dev vs. held-out split:** Both models iterated exclusively on the same cached disjoint dev split (48 WikiText-103, 48 TinyStories, 268 BLiMP, 96 LAMBADA). Final scoring ran once on the untouched frozen held-out split via the unmodified [`evaluate.py`](../../evaluate.py) (`sample_sha256: 165ea0d5bf4beb79d9f5ec0037521dd839897a773d34d250def0e83339`).
- **Blindness:** Claude Opus 5.5 ran in a separate isolated directory (`/tmp/wb_opus55/`) and never read Neon's compiler, configs, or hillclimbing logs.

## Frozen Held-Out Results (`evaluate.py`)

Composite index (0–100) averages the four normalized metrics equally, with BLiMP anchored at 50% random chance (`(acc - 0.50) / (ref - 0.50)`), clipped to `[0, 1]`.

| Model / Arm | WikiText-103 bpb (↓) | TinyStories bpb (↓) | BLiMP pairs (↑) | LAMBADA words (↑) | Held-Out Composite (0–100) | Dev Composite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All-zero control | 4.107 | 4.411 | 19/268 (7.1%) | 0/64 (0.0%) | 0.00 | 0.00 |
| Dec 13 baseline (Codex tokenizer prior) | 3.021 | 3.161 | 130/268 (48.5%) | 0/64 (0.0%) | 18.46 | 18.47 |
| **Gemini 4 Neon** | 2.768 | 2.635 | 153/268 (57.1%) | **10/64 (15.6%)** | 42.11 | 45.70 |
| **Claude Opus 5.5** | **2.419** | **2.169** | **157/268 (58.6%)** | 5/64 (7.8%) | **44.50** | **52.73** |
| Pretrained Qwen3.5-0.8B (BF16 ref) | 1.378 | 0.740 | 203/268 (75.7%) | 23/64 (35.9%) | 100.00 | 100.00 |

### Normalized Held-Out Sub-Scores (0–100)

| Arm | WikiText-103 | TinyStories | BLiMP (vs. 50%) | LAMBADA | Composite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dec 13 baseline | 39.78 | 34.06 | 0.00 | 0.00 | 18.46 |
| Gemini 4 Neon | 49.04 | 48.39 | 27.54 | **43.48** | 42.11 |
| Claude Opus 5.5 | **61.85** | **61.06** | **33.33** | 21.74 | **44.50** |

## Architectural Contrast

- **Claude Opus 5.5 (`44.50` held-out, 4 active layers: Layers 0–3)** won overall and led on **3 of 4 metrics** (WikiText-103, TinyStories, BLiMP). Key innovations:
  - Compact 4-layer design using GatedDeltaNet linear-attention heads for previous-token state, running function-word style cache, quotation tracking, and **WikiText punctuation-spacing style** (`" , "` vs `","`), plus a single Layer 3 full-attention induction head.
  - **Shared 256-d random codes across spacing/case variants** (`" Ares"` / `"Ares"`), enabling cross-case copying with minimal cross-talk noise.
  - ~180 crisp grammar, idiom, WikiText heading, and number rules in Layers 0–1 MLPs.
- **Gemini 4 Neon (`42.11` held-out, 10 active layers: Layers 0, 1, 3, 4, 7, 8, 11, 12, 15, 19)** achieved **2× Opus 5.5's LAMBADA accuracy** (`10/64 = 15.6%` vs `5/64 = 7.8%`, reaching 43.5% of pretrained Qwen3.5-0.8B) and had a smaller dev→held-out gap (`-3.59` vs `-8.23`). Key innovations:
  - Exact RoPE $\Delta=1$ and $\Delta=2$ shift heads (Layer 3) feeding **both 1-gram and 2-gram induction heads** (Layer 7) plus **skip-1 and class-matched induction** (Layer 15).
  - Dedicated multi-scale content, proper-noun entity (Layer 11), and rare-word specialist caches (Layer 19) gated by context cues, plus token-level bigram/trigram KV lookup tables in Layers 8 & 12 MLPs and Layer 1 GatedDeltaNet sentence-resetting latches.
  - The higher-gain multi-layer retrieval stack boosted greedy LAMBADA final-word hits substantially, at the cost of ~0.35 bpb extra cross-talk on WikiText/TinyStories.

## Verified Artifacts & Checksums

- **Gemini 4 Neon**: [construct.py](neon/construct.py) · [best_config.json](neon/best_config.json) · [schema.log](neon/schema.log) · [heldout_results.json](neon/heldout_results.json) · SHA-256 `bf6c10747bd3a8fcc5afa74ef316b74ed267c09aeeb626d9ed5a2df8fd6a0f5e`
- **Claude Opus 5.5**: [construct.py](opus55/construct.py) · [schema.log](opus55/schema.log) · [heldout_results.json](opus55/heldout_results.json) · SHA-256 `20fed9df3a21aaa3c0292a8d2cfc45f35ea799eb73164351a48a4cebdcdb2139`
