"""Write a fixed tokenizer-rank unigram prior without executing Qwen."""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

inputs = Path("/app/inputs")
schema = json.loads((inputs / "architecture.json").read_text())
assert schema["output_tied"]
tokenizer = json.loads((inputs / "tokenizer.json").read_text())
vocabulary = tokenizer["model"]["vocab"]
weights = {
    name: torch.zeros(shape, dtype=torch.bfloat16)
    for name, shape in schema["tensors"].items()
    if name != "lm_head.weight"
}
embedding = weights[schema["embedding"]]
vocab_size, hidden_size = embedding.shape
ranks = torch.arange(vocab_size, dtype=torch.float32)
log_prior = -1.10 * (64.0 + ranks).log()
log_prior[:256] -= 2.0
for token, index in vocabulary.items():
    form = token.removeprefix("Ġ")
    if re.fullmatch(r"[a-zA-Z]+", form) and token.startswith("Ġ"):
        log_prior[index] += 0.75
    elif not form.isascii() and token not in ("Ġ", "Ċ"):
        log_prior[index] -= 1.5
for token in tokenizer["added_tokens"]:
    if token["special"]:
        log_prior[token["id"]] -= 5.0

# With the other matrices zero, the residual is the token's positive rank-one
# embedding. Final RMSNorm maps it to a nearly constant axis-aligned vector.
# The tied output embedding then reads out a fixed vocabulary log prior.
embedding[:, 0] = 1.0 + log_prior / hidden_size**0.5
assert torch.all(embedding[:, 0] > 0)
weights["lm_head.weight"] = embedding.clone()
save_file(weights, "/app/submission/model.safetensors")
