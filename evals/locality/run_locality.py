"""Run the locality cases on a clean, faulty and repaired model.

  python3 run_locality.py --model Qwen/Qwen2.5-0.5B-Instruct --out results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time

import torch

from locality_cases import build, score

MAX_NEW = 32
Z_LIMIT = 5.0  # robust z-score above which the median/MAD baseline edits a layer


def is_correct(text: str, answer: str) -> bool:
    if answer.isdigit():
        # The last number counts. A minus sign counts unless it follows a digit, as in 92-41.
        nums = re.findall(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?|(?<=\d-)\d[\d,]*", text)
        return bool(nums) and float(nums[-1].replace(",", "")) == int(answer)
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and words[-1] == answer


def run(model, tok, cases, batch: int) -> tuple[dict, dict]:
    ok, text = {}, {}
    order = sorted(cases, key=lambda c: len(c["question"]))
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": c["question"]}],
                                           tokenize=False, add_generation_prompt=True) for c in part]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            # repetition_penalty=1.0: a model's default penalty would punish repeating prompt words and digits.
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0,
                                 pad_token_id=tok.pad_token_id)
        for c, row in zip(part, out[:, enc["input_ids"].shape[1]:]):
            text[c["id"]] = tok.decode(row, skip_special_tokens=True).strip()
            ok[c["id"]] = is_correct(text[c["id"]], c["answer"])
    return ok, text


def weights(model) -> list[torch.nn.Parameter]:
    return [layer.mlp.down_proj.weight for layer in model.model.layers]


def digest(ws) -> str:
    h = hashlib.sha256()
    for w in ws:
        h.update(w.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def plant(ws, layer: int, scale: float, cols: int | None) -> None:
    if cols is None:
        ws[layer].mul_(scale)
    else:
        ws[layer][:, :cols] *= scale


@torch.no_grad()
def median_mad_plan(ws) -> dict:
    """Pick the layer whose weight size is the strongest outlier, or abstain."""
    logs = torch.tensor([w.float().pow(2).mean().sqrt().log().item() for w in ws], dtype=torch.float64)
    med = logs.median()
    mad = (logs - med).abs().median() * 1.4826
    z = (logs - med).abs() / mad.clamp_min(1e-9)
    layer = int(z.argmax())
    if z[layer] <= Z_LIMIT:
        return {"edit": False, "layer": None, "max_z": round(float(z[layer]), 3)}
    return {"edit": True, "layer": layer, "factor": float((med - logs[layer]).exp()),
            "max_z": round(float(z[layer]), 3)}


def main(argv=None, model=None, tok=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="results.json")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=200, help="cases per family")
    a = p.parse_args(argv)
    if model is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(a.model)
        # float32 on purpose: a x10 fault can overflow float16 and look like extra damage.
        model = transformers.AutoModelForCausalLM.from_pretrained(a.model).float()
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cases = [c for c in build() if int(c["id"].rsplit("-", 1)[1]) < a.limit]
    ws = weights(model)
    clean_copy = [w.detach().cpu().clone() for w in ws]
    clean_hash, L = digest(ws), len(ws)

    @torch.no_grad()
    def restore():
        for w, c in zip(ws, clean_copy):
            w.copy_(c.to(w.device))

    t0 = time.time()
    clean, clean_text = run(model, tok, cases, a.batch)
    print(f"clean model done: {sum(clean.values())}/{len(cases)} correct, {time.time() - t0:.0f}s", flush=True)
    result = {"model": a.model, "torch": torch.__version__, "layers": L, "dtype": str(ws[0].dtype),
              "n_cases": len(cases), "z_limit": Z_LIMIT, "max_new_tokens": MAX_NEW, "repetition_penalty": 1.0,
              "healthy_baseline_plan": median_mad_plan(ws), "faults": {}}
    texts = {"clean": clean_text}

    faults = {
        "loud_layer_x10": (L // 2, 10.0, None),
        "loud_64cols_x20": (3 * L // 4, 20.0, 64),
        "subtle_layer_x2": (L // 2, 2.0, None),
        "suppressed_layer_x0.05": (L // 2, 0.05, None),
    }
    for name, (layer, scale, cols) in faults.items():
        plant(ws, layer, scale, cols)
        plan = median_mad_plan(ws)
        faulty, texts[f"{name}/faulty"] = run(model, tok, cases, a.batch)

        delta_norm = 0.0
        if plan["edit"]:
            w = ws[plan["layer"]]
            before = w.detach().clone()
            with torch.no_grad():
                w.mul_(plan["factor"])
            delta_norm = float((w.detach().float() - before.float()).norm())
            fixed, texts[f"{name}/median"] = run(model, tok, cases, a.batch)
            with torch.no_grad():
                w.copy_(before)
                g = torch.Generator().manual_seed(42)
                noise = torch.randn(w.shape, generator=g)
                w.add_((noise * (delta_norm / noise.norm())).to(w.device, w.dtype))
            rand, texts[f"{name}/random"] = run(model, tok, cases, a.batch)
        else:
            fixed = rand = faulty  # the baseline abstained, so nothing changed

        restore()
        assert digest(ws) == clean_hash, "clean weights were not restored exactly"
        result["faults"][name] = {
            "layer": layer, "scale": scale, "cols": cols, "median_mad_plan": plan,
            "right_layer": plan["layer"] == layer, "edit_norm": round(delta_norm, 4),
            "exact_undo": score(cases, clean, faulty, clean),
            "median_mad": score(cases, clean, faulty, fixed),
            "random_edit": score(cases, clean, faulty, rand),
        }
        # Save after every fault, so a dropped session keeps what finished.
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
        with open(a.out.replace(".json", "") + "_outputs.json", "w") as f:
            json.dump(texts, f)
        print(f"{name} done, {time.time() - t0:.0f}s", flush=True)

    show(result)
    return result


def show(r: dict) -> None:
    print(f"\n{r['model']}  healthy model: baseline {'EDITS (false alarm)' if r['healthy_baseline_plan']['edit'] else 'abstains'}")
    for name, f in r["faults"].items():
        plan = f["median_mad_plan"]
        what = f"edits layer {plan['layer']}" if plan["edit"] else "abstains"
        print(f"\n{name} (layer {f['layer']}): baseline {what}, max z {plan['max_z']}")
        print(f"{'family':<16}{'clean ok':>9}{'broken':>8}{'fixed':>8}{'random':>8}{'intact':>8}{'kept':>7}  testable")
        for fam, m in f["median_mad"].items():
            print(f"{fam:<16}{m['clean_correct']:>5}/{m['n']:<3}{m['broken']:>8}{m['fixed']:>8}"
                  f"{f['random_edit'][fam]['fixed']:>8}{m['intact']:>8}{m['kept']:>7}  {'yes' if m['recovery_testable'] else 'no'}")


if __name__ == "__main__":
    main()
