"""Fixed read-only arithmetic verification diagnostic. No updates or edit proposals."""
import sys, json, random, time, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
import stage7a as a
import stage10a as b
require = a.require
DEV = a.DEV
BASE = '7fb38a2f8bbe10166abdc823018b7dba73827cc1'
POLICY = {'calls':48, 'primary':'matched count-only versus explicitly reported percentage accuracy',
          'model_frozen':True, 'training':False, 'interventions':False,
          'adaptive_selection':False, 'scope':'fixed fictional arithmetic verification records',
          'reference':'first record repeats the Stage13A supported claim; other five are fresh',
          'analysis':'report both conditions and correctness transitions; no pass threshold'}
ACTION = 'APPROVE ARITHMETIC48'
REFERENCE_HASHES = {'0':'232868144244165f793e0618b27ce28f8f8e6ffd4cc2431eb25e8d006641b763','2':'0e0d3d2857632c5c3a181beb4364cefec0bb6202bb2d542ed011ea469a021305'}
DATA = [(18,20,90,80),(14,20,70,80),(21,25,84,80),
        (9,12,75,80),(16,25,64,60),(24,30,80,90)]

def cases():
    out=[]
    for i,(n,d,r,f) in enumerate(DATA):
        require(100*n==d*r and r!=f, 'arithmetic key')
        paragraph=f'A classifier got {n} of {d} examples correct in a fixed test. No examples from other domains were evaluated.'
        qs=[f'Does the passage establish this claim: The classifier scored {r} percent on the specified test.',
            f'Does the passage establish this claim: The classifier scored {f} percent on the specified test.']
        ans=['TRUE','FALSE']
        for condition in ('counts_only','reported_percentage'):
            text=paragraph if condition=='counts_only' else paragraph+f' The recorded accuracy on this test was {r} percent.'
            out.append({'record':i,'condition':condition,'paragraph':text,'questions':qs[:],'answers':ans[:]})
    return out

def summarize(records):
    require(set(records)=={(g,v,l) for g in range(12) for v in range(2) for l in range(2)}, 'Incomplete coverage')
    def correct(g,v,l):
        r=records[g,v,l]; return r['selected']==r['target']
    def subset(groups):
        return {'correct_views':sum(correct(g,v,l) for g in groups for v in range(2) for l in range(2)),
                'views':4*len(groups),
                'fully_correct_records':sum(all(correct(g,v,l) for v in range(2) for l in range(2)) for g in groups),
                'true_claim_correct':sum(correct(g,0,l) for g in groups for l in range(2)),
                'false_claim_correct':sum(correct(g,1,l) for g in groups for l in range(2))}
    def transitions(ids):
        counts={'both_correct':0,'counts_only_correct':0,'reported_only_correct':0,'neither_correct':0}
        for i in ids:
            for v in range(2):
                for l in range(2):
                    x,y=correct(2*i,v,l),correct(2*i+1,v,l)
                    k='both_correct' if x and y else 'counts_only_correct' if x else 'reported_only_correct' if y else 'neither_correct'
                    counts[k]+=1
        return counts
    return {'views':len(records), 'correct':sum(r['selected']==r['target'] for r in records.values()),
            'ties':sum(r['selected'] is None for r in records.values()),
            'counts_only':subset(list(range(0,12,2))), 'reported_percentage':subset(list(range(1,12,2))),
            'fresh_counts_only':subset(list(range(2,12,2))), 'fresh_reported_percentage':subset(list(range(3,12,2))),
            'transitions_all':transitions(range(6)), 'transitions_fresh':transitions(range(1,6)),
            'reference_supported_claim':{c:[records[g,0,l]['selected'] for l in range(2)] for g,c in enumerate(('counts_only','reported_percentage'))},
            'record_results':[{'record':i,'counts_only_correct':subset([2*i])['correct_views'],'reported_percentage_correct':subset([2*i+1])['correct_views']} for i in range(6)]}

def selftest():
    cs=cases(); require(len(cs)==12 and len({c['paragraph'] for c in cs})==12 and all(sorted(c['answers'])==['FALSE','TRUE'] for c in cs),'case balance')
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
        expected={'correct':(48,6,6,0),'yes':(24,0,0,0),'tie':(0,0,0,48)}[mode]
        require((sm['correct'],sm['counts_only']['fully_correct_records'],sm['reported_percentage']['fully_correct_records'],sm['ties'])==expected,'control '+mode)
    print('[PASS] Scope, label balance, layout mapping, scoring and three synthetic controls')

def verify(out, ph, mh):
    require(a.sha(out/'plan.json')==ph and a.sha(out/'manifest.json')==mh,'anchor mismatch')
    require(a.load(out/'manifest.json')==a.inventory(out),'inventory mismatch')
    plan=a.load(out/'plan.json'); require(plan['cases']==cases() and plan['policy']==POLICY and plan['schema']=='selfedit.stage13b.arithmetic-verification.v1' and plan['source_sha']==a.sha(Path(__file__)),'frozen protocol')
    require(a.load(out/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph},'approval')
    before=a.load(out/'before.json'); require(before==a.load(out/'after.json'),'state mismatch')
    actual={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(actual==plan['expected_parameters'] and len(actual)==339 and set(before)-set(actual)=={'buffer/model.rotary_emb.inv_freq'},'registry')
    specs=plan['specs']; require(len(specs)==48,'scope'); records={}
    require(plan['reference_hashes']==REFERENCE_HASHES,'reference scope')
    for i,h in plan['reference_hashes'].items(): require(a.sha(out/f'view-{int(i):03d}.f32')==h,'reference vector parity')
    for i,s in enumerate(specs):
        g,l,v=i//4,(i%4)//2,i%2
        require((s['id'],s['group'],s['layout'],s['variant'],s['target'],s['order'])==(i,g,l,v,cases()[g]['answers'][v],['TRUE','FALSE'] if l==0 else ['FALSE','TRUE']),'spec mapping')
        require(0<len(s['ids'])<=512 and len(s['legal'])==2 and len(set(s['legal']))==2 and all(type(t) is int and 0<=t<a.VOCAB for t in s['ids']+s['legal']),'token metadata')
        result=b.score((out/f'view-{i:03d}.f32').read_bytes(),s)
        records[g,v,l]={'target':s['target'],'selected':result['selected']}
    require(summarize(records)==a.load(out/'summary.json'),'summary mismatch')
    status=a.load(out/'status.json'); require(status['status']=='complete' and status['calls']==48 and 0<=status['peak_reserved']<=6*2**30,'status')
    require(set(a.inventory(out))=={'plan.json','release.json','before.json','after.json','summary.json','status.json','stage13b.py'}|{f'view-{i:03d}.f32' for i in range(48)},'coverage')
    print('[PASS] Fresh-process evidence replay'); print(json.dumps(summarize(records),indent=2))

if sys.argv[2]=='selftest': selftest(); sys.exit(0)
if sys.argv[2]=='verify': verify(Path(sys.argv[3]),sys.argv[4],sys.argv[5]); sys.exit(0)
require(sys.argv[2]=='run','mode')
RUN=Path(sys.argv[3]); OUT=RUN/'evidence'
require(not OUT.exists(),'existing evidence')
require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASE,'protected checkpoint')
require(not subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip(),'working tree')
selftest()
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

require(len(specs) == 48, "Scope mismatch")
parent13=DEV/'Stage13A-20261205-155618'/'evidence'
require(a.sha(parent13/'plan.json')=='137589f77a03be74df63c61675b3b0b574227374b5482cbfd33fe72f7445c6c1' and a.sha(parent13/'manifest.json')=='dc437a5c0194f1ae9349d50329589ca94f81d83abe205e6a8b330612ab45b054','Stage13A anchors')
old13=a.load(parent13/'plan.json')
require(old13['checkpoint_hashes']==hashes,'Stage13A checkpoint')
reference_hashes={}
old_manifest=a.load(parent13/'manifest.json')
for new_id,old_id in ((0,37),(2,39)):
    require(all(specs[new_id][k]==old13['specs'][old_id][k] for k in ('text','ids','legal','target','order','layout')),'Reference prompt parity')
    old_name=f'view-{old_id:03d}.f32'
    require(a.sha(parent13/old_name)==old_manifest[old_name],'Reference vector hash')
    reference_hashes[str(new_id)]=old_manifest[old_name]
require(reference_hashes==REFERENCE_HASHES,'Reference vector anchors')
print('[PASS] Exact reference prompts verified')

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
    "schema": "selfedit.stage13b.arithmetic-verification.v1",
    "source_sha": a.sha(Path(__file__)),
    "base": BASE,
    "checkpoint_hashes": hashes,
    "expected_parameters": expected,
    "packages": versions,
    "cases": cs,
    "specs": specs,
    "policy": POLICY,
    "reference_hashes": reference_hashes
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
    OUT / "stage13b.py"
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

        if str(s['id']) in reference_hashes:
            require(hashlib.sha256(raw).hexdigest()==reference_hashes[str(s['id'])], 'Reference full-vector parity mismatch')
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
                f"Completed {len(records)//4}/12 groups",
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
    print("STAGE 13B COMPLETE")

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
