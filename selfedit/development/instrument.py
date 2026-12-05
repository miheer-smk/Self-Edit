"""Batch-one, no-cache greedy measurement. No sampling or externally supplied answers."""
from __future__ import annotations

import time
import numpy as np

from ..native.protocol import sha
from ..r1.evidence import publish
from .design import LABELS, POLICY, VOCAB
from .metrics import FREE, VIEWS, render


def prompt_ids(tok, prompt, selection):
    if not selection:
        text = prompt
    else:
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encode = lambda x: tok.encode(x, add_special_tokens=False)
    ids = encode(text)
    if not 1 <= len(ids) <= POLICY["max_input"] or any(t < 0 or t >= VOCAB for t in ids):
        raise ValueError("invalid singleton token sequence")
    labels = []
    if selection:
        for label in LABELS:
            token = encode(label)
            if len(token) != 1 or encode(text + label) != ids + token or tok.decode(token) != label:
                raise ValueError("handle not a single token at the actual chat boundary")
            labels.append(token[0])
        if len(set(labels)) != 4 or any(i < 0 or i >= VOCAB for i in labels):
            raise ValueError("invalid handle IDs")
    return {"text": text, "input_ids": ids, "legal_ids": labels}


def compile_inputs(tok, case):
    inputs = {v: prompt_ids(tok, render(case, v), True) for v in VIEWS}
    inputs["behavior"] = prompt_ids(tok, case["probe"], False)
    if inputs["truth"] != inputs["clean_table"]:
        raise ValueError("clean and damaged editor input mismatch")
    return inputs


def first_step(logits, labels):
    x = logits.astype(np.float64)
    top = int(x.argmax())
    log_z = float(x[top] + np.log(np.exp(x - x[top]).sum()))
    return {"top": top, "top_logit": float(x[top]), "legal_logits": [float(x[i]) for i in labels],
            "log_normalizer": log_z, "legal_mass": float(np.exp(x[labels] - log_z).sum()),
            "logits_sha256": sha(logits.tobytes())}


def decode_reply(tok, tokens, eos):
    if not 1 <= len(tokens) <= POLICY["max_free"] or any(t in eos for t in tokens[:-1]):
        raise ValueError("invalid generation record")
    ended = tokens[-1] in eos
    content = tokens[:-1] if ended else tokens
    stop = "eos" if ended else "limit"
    if any(i < 0 or i >= len(tok) for i in content):
        stop = "unassigned_id"
    if stop == "limit" and len(tokens) != POLICY["max_free"]:
        raise ValueError("premature truncation")
    text = ("" if stop == "unassigned_id" else
            tok.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False))
    return {"ids": tokens, "stop": stop, "text": text}


class Instrument:
    def __init__(self, model, tok, torch):
        self.model, self.tok, self.torch = model, tok, torch
        self.calls = self.processed = 0
        ids = model.generation_config.eos_token_id
        self.eos = sorted(set(([ids] if isinstance(ids, int) else list(ids)) + [tok.eos_token_id]))
        if not self.eos or any(type(x) is not int or not 0 <= x < VOCAB for x in self.eos):
            raise ValueError("invalid stop IDs")

    def forward(self, ids):
        torch = self.torch
        if self.calls >= POLICY["max_calls"] or not 1 <= len(ids) <= 256:
            raise RuntimeError("forward budget or sequence bound")
        self.calls += 1
        self.processed += len(ids)
        torch.cuda.synchronize(0)
        begin = time.perf_counter()
        with torch.no_grad():
            tokens = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            out = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                             use_cache=False, logits_to_keep=1, return_dict=True,
                             output_hidden_states=False, output_attentions=False)
            if tuple(out.logits.shape) != (1, 1, VOCAB):
                raise ValueError("unexpected logit shape")
            logits = out.logits[0, -1].float().cpu().numpy().astype("<f4", copy=False)
        torch.cuda.synchronize(0)
        elapsed = time.perf_counter() - begin
        if not np.isfinite(logits).all():
            raise FloatingPointError("nonfinite model output")
        return logits, {"seconds": elapsed, "length": len(ids), "top": int(logits.argmax()),
                        "logits_sha256": sha(logits.tobytes())}

    def behavior(self, folder, spec, phase):
        logits, meta = self.forward(spec["input_ids"])
        raw = logits.tobytes()
        with (folder / f"{phase}.f32").open("xb") as stream:
            stream.write(raw)
        publish(folder / f"{phase}.json", meta)
        return raw

    def view(self, folder, spec, kind):
        ids = spec["input_ids"]
        logits, meta = self.forward(ids)
        first = first_step(logits, spec["legal_ids"])
        steps, generation = [meta], None
        if kind in FREE:
            # The first unrestricted argmax shares the prefill. No legal-token mask.
            tokens = [meta["top"]]
            while (tokens[-1] not in self.eos and tokens[-1] < len(self.tok)
                   and len(tokens) < POLICY["max_free"]):
                _, step = self.forward(ids + tokens)
                steps.append(step)
                tokens.append(step["top"])
            generation = decode_reply(self.tok, tokens, self.eos)
        record = {"first": first, "steps": steps, "generation": generation}
        publish(folder / f"view-{kind}.json", record)
        return record
