"""Fixed read-only judgement of recorded experimental evidence. No updates or edit proposals."""
import sys, json, random, time, shutil, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
import stage7a as a
import stage10a as b
require = a.require
DEV = a.DEV
BASE = '7fb38a2f8bbe10166abdc823018b7dba73827cc1'
POLICY = {'calls':24, 'primary':'all four judgements correct per group',
          'operational_target':'none; descriptive results only',
          'model_frozen':True, 'training':False, 'interventions':False,
          'adaptive_selection':False, 'scope':'fixed historical evidence judgement only; no edit proposals'}
ACTION = 'APPROVE RECORDS24'

# Each record has a justified claim and a deliberately unsupported claim.
# All records summarize historical experiments; no neural-edit instructions.
DATA = [('matched_controls', 'In Stage 9A, the original model and sham-instrumented model produced byte-identical full prediction vectors on all 32 tested prompts. No other prompt was evaluated in this sham comparison.', 'The sham reproduced the original prediction vectors on the 32 tested prompts.', 'The sham comparison established equivalence on prompts outside the tested set.'), ('matched_controls', 'In Stage 9A, one whole-block output replacement caused 8 of 13 previously correct predictions in the primary group and 5 of 8 previously correct predictions in the successful control group to become incorrect. The groups comprised three primary families and one control family.', 'The replacement disrupted previously correct predictions in both tested groups.', 'The replacement selectively disrupted previously correct predictions in the primary group while preserving all previously correct control predictions.'), ('causal_scope', 'In Stage 13B, the same model weights were used in two conditions. The counts-only condition had 13 correct predictions out of 24. The condition containing the explicitly calculated percentage had 24 correct predictions out of 24. No independent arithmetic readout or internal intervention was performed.', 'The recorded predictions depended on which numerical representation was presented.', 'The comparison established which internal computation generated the counts-only errors.'), ('causal_scope', 'Stage 9A examined temporary internal output replacement. Stage 13B examined counts-only and explicitly reported percentage prompts. Both used the same checkpoint, but there were no identical input token sequences across these experiments. No internal output replacement was performed on the Stage 13B prompts.', 'The two experiments used a common checkpoint but different tested inputs.', 'The two experiments measured the output-replacement effect directly on the Stage 13B arithmetic prompts.'), ('verification', 'Stage 13B reproduced two historical full prediction vectors byte for byte. The remaining 46 presentations were not exact historical reference checks. All 48 prediction vectors were saved.', 'The two designated historical reference predictions were reproduced exactly.', 'All 48 presentations were checked for exact agreement against historical prediction vectors.'), ('verification', 'Stage 14A reconstructed correctness from archived prediction vectors and confirmed that the recorded before and after model-state records were identical. It loaded no model and performed no new inference.', 'The analysis reconstructed the recorded correctness results without generating new predictions.', 'The analysis independently generated new GPU predictions to verify the previous results.')]

def cases():
    out=[]
    for i,(category, passage, supported, unsupported) in enumerate(DATA):
        qs=['Does the passage establish this claim: '+supported,
            'Does the passage establish this claim: '+unsupported]
        ans=['TRUE','FALSE']
        if i%2: qs.reverse(); ans.reverse()
        out.append({'category':category,'paragraph':passage,'questions':qs,'answers':ans})
    return out

def summarize(records):
    require(set(records)=={(g,v,l) for g in range(6) for v in range(2) for l in range(2)}, 'Incomplete coverage')
    def correct(g,v,l):
        r=records[g,v,l]; return r['selected']==r['target']
    cats={}
    for c in ('matched_controls','causal_scope','verification'):
        gs=[g for g,r in enumerate(DATA) if r[0]==c]
        cats[c]={'correct_views':sum(correct(g,v,l) for g in gs for v in range(2) for l in range(2)),
                 'fully_correct_groups':sum(all(correct(g,v,l) for v in range(2) for l in range(2)) for g in gs), 'groups':len(gs)}
    full=sum(all(correct(g,v,l) for v in range(2) for l in range(2)) for g in range(6))
    return {'views':len(records),'correct':sum(r['selected']==r['target'] for r in records.values()),
            'supported_claim_correct':sum(r['target']=='TRUE' and r['selected']=='TRUE' for r in records.values()),
            'unsupported_claim_correct':sum(r['target']=='FALSE' and r['selected']=='FALSE' for r in records.values()),
            'unsupported_claim_accepted':sum(r['target']=='FALSE' and r['selected']=='TRUE' for r in records.values()),
            'ties':sum(r['selected'] is None for r in records.values()),
            'fully_correct_groups':full,'categories':cats}

def selftest():
    cs=cases(); require(len(cs)==6 and len({c['paragraph'] for c in cs})==6 and all(sorted(c['answers'])==['FALSE','TRUE'] for c in cs),'case balance')
    class Tok:
        def apply_chat_template(self,msg,**kw): return msg[-1]['content']+'\n'
        def encode(self,s,**kw): return [ord(c) for c in s]
        def decode(self,ts): return ''.join(map(chr,ts))
    # Test rendering with a compact synthetic tokenizer; actual Qwen tokenizer is checked at admission.
    rows=b.specs_for({'paragraph':'A test record.','questions':['Is claim A supported?','Is claim B supported?'],'answers':['TRUE','FALSE']},Tok())
    require(len(rows)==4 and [(s['layout'],s['variant']) for s in rows]==[(0,0),(0,1),(1,0),(1,1)],'layout coverage')
    for mode in ('correct','yes','tie'):
        r={}
        for g,c in enumerate(cs):
            for v,t in enumerate(c['answers']):
                for l in range(2):
                    order=['TRUE','FALSE'] if l==0 else ['FALSE','TRUE']
                    s={'order':order,'legal':[10,11],'target':t}
                    x=np.zeros(a.VOCAB,dtype='<f4')
                    pred=t if mode=='correct' else 'TRUE' if mode=='yes' else None
                    if pred is not None: x[s['legal'][order.index(pred)]]=2
                    r[g,v,l]={'target':t,'selected':b.score(x.tobytes(),s)['selected']}
        sm=summarize(r)
        expected={'correct':(24,6,0,0),'yes':(12,0,12,0),'tie':(0,0,0,24)}[mode]
        require((sm['correct'],sm['fully_correct_groups'],sm['unsupported_claim_accepted'],sm['ties'])==expected,'control '+mode)
    print('[PASS] Scope, label balance, layout mapping, scoring and three synthetic controls')

def verify(out, ph, mh):
    require(a.sha(out/'plan.json')==ph and a.sha(out/'manifest.json')==mh,'anchor mismatch')
    require(a.load(out/'manifest.json')==a.inventory(out),'inventory mismatch')
    plan=a.load(out/'plan.json'); require(plan['cases']==cases() and plan['policy']==POLICY and plan['schema']=='selfedit.stage14b.evidence-judgement.v1' and plan['source_sha']==a.sha(Path(__file__)),'frozen protocol')
    require(a.load(out/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph},'approval')
    before=a.load(out/'before.json'); require(before==a.load(out/'after.json'),'state mismatch')
    actual={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(actual==plan['expected_parameters'] and len(actual)==339 and set(before)-set(actual)=={'buffer/model.rotary_emb.inv_freq'},'registry')
    specs=plan['specs']; require(len(specs)==24,'scope'); records={}
    for i,s in enumerate(specs):
        g,l,v=i//4,(i%4)//2,i%2
        require((s['id'],s['group'],s['layout'],s['variant'],s['target'],s['order'])==(i,g,l,v,cases()[g]['answers'][v],['TRUE','FALSE'] if l==0 else ['FALSE','TRUE']),'spec mapping')
        require(0<len(s['ids'])<=512 and len(s['legal'])==2 and len(set(s['legal']))==2 and all(type(t) is int and 0<=t<a.VOCAB for t in s['ids']+s['legal']),'token metadata')
        result=b.score((out/f'view-{i:03d}.f32').read_bytes(),s)
        records[g,v,l]={'target':s['target'],'selected':result['selected']}
    require(summarize(records)==a.load(out/'summary.json'),'summary mismatch')
    status=a.load(out/'status.json'); require(status['status']=='complete' and status['calls']==24 and 0<=status['peak_reserved']<=6*2**30,'status')
    require(set(a.inventory(out))=={'plan.json','release.json','before.json','after.json','summary.json','status.json','stage14b.py'}|{f'view-{i:03d}.f32' for i in range(24)},'coverage')
    print('[PASS] Fresh-process evidence replay'); print(json.dumps(summarize(records),indent=2))

if sys.argv[2]=='selftest': selftest(); sys.exit(0)
if sys.argv[2]=='verify': verify(Path(sys.argv[3]),sys.argv[4],sys.argv[5]); sys.exit(0)
require(sys.argv[2]=='run','mode')
RUN=Path(sys.argv[3]); OUT=RUN/'evidence'
require(not OUT.exists(),'existing evidence')
require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASE,'protected checkpoint')
require(not subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip(),'working tree')
selftest()

import hashlib
for path, expected_hash in (
    (ROOT / "evidence/stage9a/SELF-EDIT_Stage9A_Evidence.zip", "59467302d2f9bbc91dd53182a537044d4e3756a908c9d91304e49efa6f4a7e40"),
    (DEV / "Stage13B-20261205-160517/SELF-EDIT_Stage13B_Evidence.zip", "dd9bb007b1d87f29d63652aceaff33018f96631dcc4656348cd10ac44ab6f3e0"),
):
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash, "Historical archive mismatch")
print("[PASS] Historical archives verified")

from stage5 import settings
from selfedit.comparison import protocol as p
from selfedit.native import canary
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import psutil

versions = settings()

parent = (
    DEV / "evidence" /
    "SELF-EDIT-Stage10A-BoolQ24-v1"
)

require(
    a.sha(parent / "plan.json") ==
    "598868ba663c74e0fea2cbaf5f2341572f8ee33f813a2ba622464cd18ce141a4",
    "Parent plan mismatch"
)

require(
    a.sha(parent / "manifest.json") ==
    "9ab53730af5decda394b4e71d11f7528ef90c21845ad825726e3889f86d25979",
    "Parent manifest mismatch"
)

prev = a.load(parent / "plan.json")

snapshot = (
    DEV / "cache/huggingface/hub" /
    "models--Qwen--Qwen2.5-1.5B-Instruct" /
    "snapshots" / p.REVISION
)

hashes, expected = p.checkpoint(
    snapshot,
    DEV / "logs/Stage6B-checkpoint/checkpoint_manifest.json"
)

require(
    hashes == prev["checkpoint_hashes"]
    and expected == prev["expected_parameters"]
    and versions == prev["packages"],
    "Checkpoint or environment mismatch"
)

parent12=DEV/'Stage12D-20261205-154722'/'evidence'
require(a.sha(parent12/'plan.json')=='bb2354edb5db27e304e35afa86c98bab52c8ce775b0d65661c8125fc29265e8e' and a.sha(parent12/'manifest.json')=='13a827244be69fb92bb44f1a7d122862042a43427c2f783afaed92699cd4d9ff','Stage12D anchors')
require(a.load(parent12/'plan.json')['checkpoint_hashes']==hashes,'Stage12D checkpoint')
print("[PASS] Frozen checkpoint verified")

tok = AutoTokenizer.from_pretrained(
    str(snapshot),
    local_files_only=True,
    trust_remote_code=False,
    use_fast=True
)

cs = cases()
specs = []

for g,c in enumerate(cs):

    rows = b.specs_for(c,tok)

    require(
        rows is not None and len(rows) == 4,
        "Tokenizer admission"
    )

    for s in rows:
        specs.append(dict(s,group=g,id=len(specs)))

require(len(specs) == 24, "Scope mismatch")

def admission():

    require(torch.cuda.is_available(), "CUDA unavailable")

    torch.cuda.set_device(0)

    require(
        torch.cuda.get_device_name(0) ==
        "NVIDIA GeForce RTX 4060 Laptop GPU"
        and torch.cuda.is_bf16_supported(
            including_emulation=False
        ),
        "GPU mismatch"
    )

    ram = psutil.virtual_memory().available / 2**30
    vram = torch.cuda.mem_get_info(0)[0] / 2**30

    print(
        f"Admission RAM {ram:.3f} GiB; "
        f"VRAM {vram:.3f} GiB"
    )

    require(
        ram >= 3.5 and vram >= 5,
        "Insufficient headroom"
    )


admission()

plan = {
    "schema": "selfedit.stage14b.evidence-judgement.v1",
    "source_sha": a.sha(Path(__file__)),
    "base": BASE,
    "checkpoint_hashes": hashes,
    "expected_parameters": expected,
    "packages": versions,
    "cases": cs,
    "specs": specs,
    "policy": POLICY
}

key = a.digest(plan)

approval = ACTION + " " + key

print("Plan SHA-256:", key)
print(approval)

require(
    input("Paste ENTIRE approval line > ").strip()
    == approval,
    "Approval mismatch"
)

admission()

OUT.mkdir()

a.save(OUT / "plan.json", plan)

a.save(
    OUT / "release.json",
    {"plan_sha": key, "phrase": approval}
)

shutil.copyfile(
    Path(__file__),
    OUT / "stage14b.py"
)

records = {}
start = time.perf_counter()

try:

    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(11)

    torch.use_deterministic_algorithms(True)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.cuda.set_per_process_memory_fraction(
        0.75,
        device=0
    )

    torch.cuda.reset_peak_memory_stats(0)

    model, info = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map={"":"cuda:0"},
        output_loading_info=True,
        attn_implementation="eager"
    )

    require(
        type(model).__name__ == "Qwen2ForCausalLM"
        and not any(
            info.get(k) for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs"
            )
        )
        and all(
            getattr(model.config,k) == v
            for k,v in p.CONFIG.items()
        ),
        "Model load integrity"
    )

    model.eval().requires_grad_(False)

    before = canary._state(model)

    p.state_check(before,expected)

    a.save(OUT / "before.json",before)

    for s in specs:

        with torch.inference_mode():

            x = torch.tensor(
                [s["ids"]],
                dtype=torch.long,
                device="cuda:0"
            )

            o = model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
                output_hidden_states=False,
                output_attentions=False
            )

            require(
                tuple(o.logits.shape) == (1,1,a.VOCAB),
                "Logit shape"
            )

            raw = (
                o.logits[0,-1]
                .float().cpu().numpy()
                .astype("<f4",copy=False)
                .tobytes()
            )

            del o

        torch.cuda.synchronize(0)

        require(
            torch.cuda.max_memory_reserved(0)
            <= 6*2**30,
            "VRAM cap"
        )

        result = b.score(raw,s)

        arr = np.frombuffer(raw,dtype="<f4")

        vals = {
            label: float(arr[t])
            for label,t in zip(
                s["order"],s["legal"]
            )
        }

        records[
            s["group"],s["variant"],s["layout"]
        ] = {
            "target": s["target"],
            "selected": result["selected"],
            "yes_minus_no":
                vals["TRUE"] - vals["FALSE"]
        }

        (OUT / f"view-{s['id']:03d}.f32").write_bytes(raw)

        if len(records) % 4 == 0:
            print(
                f"Completed {len(records)//4}/6 groups",
                flush=True
            )

    after = canary._state(model)

    require(before == after,"Model state changed")

    a.save(OUT / "after.json",after)

    summary = summarize(records)

    a.save(OUT / "summary.json",summary)

    a.save(
        OUT / "status.json",
        {
            "status": "complete",
            "calls": len(records),
            "peak_reserved":
                torch.cuda.max_memory_reserved(0),
            "seconds": time.perf_counter()-start
        }
    )

    replay = {}

    for s in specs:

        raw = (
            OUT / f"view-{s['id']:03d}.f32"
        ).read_bytes()

        result = b.score(raw,s)

        arr = np.frombuffer(raw,dtype="<f4")

        vals = {
            label: float(arr[t])
            for label,t in zip(
                s["order"],s["legal"]
            )
        }

        replay[
            s["group"],s["variant"],s["layout"]
        ] = {
            "target": s["target"],
            "selected": result["selected"],
            "yes_minus_no":
                vals["TRUE"] - vals["FALSE"]
        }

    require(
        summarize(replay) == summary,
        "Saved-vector replay mismatch"
    )

    a.save(OUT / "manifest.json",a.inventory(OUT))

    print("\n===== SCIENTIFIC RESULTS =====")
    print(json.dumps(summary,indent=2))
    print("[PASS] Saved-vector replay")
    print("[PASS] Model state unchanged")
    print("STAGE 14B COMPLETE")

except BaseException as e:

    a.save(
        OUT / "abort.json",
        {
            "error": type(e).__name__,
            "message": str(e)[:1500],
            "completed_views": len(records)
        }
    )

    raise
