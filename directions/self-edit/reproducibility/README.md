# Reproducibility records

The original Windows experiments used:

- Python 3.13.5
- PyTorch 2.10.0+cu128
- NumPy 2.3.5
- Transformers 4.57.6
- Hugging Face Hub 0.36.0
- Accelerate 1.12.0
- Safetensors 0.8.0
- NVIDIA RTX 4060 Laptop GPU

Model revisions:

- Qwen/Qwen2.5-0.5B-Instruct:
  7ae557604adf67be50417f59c2c2f167def9a775
- Qwen/Qwen2.5-1.5B-Instruct:
  989aa7980e4cf806f80c7fef2b1adb7bc71aa306

Model weights, runtime installations, caches and virtual
environments are intentionally not included.

The existing GitHub packaging configuration is retained.
The historical Stage 6C pyproject is separately preserved.
Dependency lock regeneration and portability testing were
not performed during this archival consolidation.
