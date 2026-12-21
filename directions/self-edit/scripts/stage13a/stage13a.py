"""Fixed read-only scientific-evidence judgement benchmark. No updates or edit proposals."""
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
POLICY = {'calls':48, 'primary':'all four judgements correct per group',
          'operational_target':'at least 10/12 groups fully correct',
          'model_frozen':True, 'training':False, 'interventions':False,
          'adaptive_selection':False, 'scope':'synthetic laboratory evidence only'}
ACTION = 'APPROVE EVIDENCE48'

# Each record has a justified claim and a deliberately unsupported claim.
# All premises are stipulated fictional laboratory records, not neural-edit instructions.
DATA = [
 ('association', 'A survey measured 40 plants. Plants receiving more sunlight were taller on average. The groups also differed in water supply; sunlight was not assigned by the researchers.', 'The measured plants showed an association between sunlight and height.', 'The survey isolated the causal effect of sunlight alone.'),
 ('association', 'A study measured 100 students. Students who used the library more often had higher test scores. Prior achievement was not measured and library use was not assigned.', 'The measured students showed an association between library use and scores.', 'The study established that library use alone caused the higher scores.'),
 ('association', 'A weather station recorded 30 days. Higher outdoor temperature coincided with higher electricity use. No intervention was performed, and other factors were not controlled.', 'Higher temperature and higher electricity use coincided in these records.', 'The records proved temperature was the only cause of electricity use.'),
 ('association', 'An observational study found that shops with longer opening hours had higher sales. The shops also differed in size. No changes to opening hours were assigned.', 'Longer opening hours were associated with higher sales in the observed shops.', 'The study isolated the causal effect of opening hours independently of shop size.'),
 ('controlled_test', 'An experiment randomly assigned otherwise identical samples to two temperatures. The only assigned difference was temperature. Under these stipulated conditions the warmer samples dissolved faster.', 'Temperature affected dissolution in this controlled experiment.', 'The experiment established that temperature is the only factor affecting dissolution in every liquid.'),
 ('controlled_test', 'Two otherwise identical lamps were tested under identical conditions except for the assigned voltage. The measured brightness differed. No other voltages or lamp designs were tested.', 'The assigned voltage change affected brightness for the tested lamps.', 'The experiment established the brightness response of every possible lamp design.'),
 ('controlled_test', 'Identical test sheets were randomly assigned to two storage conditions, which differed only in humidity. The high-humidity sheets absorbed more moisture in this experiment.', 'Humidity affected moisture absorption under these experimental conditions.', 'The experiment proved that humidity is the only factor that can affect moisture absorption.'),
 ('controlled_test', 'A controlled experiment assigned identical containers different lid types while holding the other conditions fixed. The measured evaporation rates differed. Only water at room temperature was tested.', 'Lid type affected evaporation in the specified experiment.', 'The experiment established evaporation rates for all liquids and temperatures.'),
 ('verification', 'An analyst recalculated accuracy from saved predictions and labels. The recalculated score matched the published score. No new predictions were generated.', 'The reported score was reproduced from the saved records.', 'The model was independently rerun to generate new predictions.'),
 ('verification', 'A classifier got 18 of 20 examples correct in a fixed test. No examples from other domains were evaluated.', 'The classifier scored 90 percent on the specified test.', 'The experiment established 90 percent accuracy on all other domains.'),
 ('verification', 'Two copies of a file had identical SHA-256 checksums and a byte-by-byte comparison found no differences. The file contents were not checked for factual accuracy.', 'The two checked files had identical bytes.', 'The comparison established that every statement in the files was factually true.'),
 ('verification', 'A reviewer checked that each of 30 reported measurements was copied correctly from a laboratory log. The instruments were not independently calibrated or tested by the reviewer.', 'The reviewer verified transcription of the 30 measurements.', 'The reviewer independently established that the instruments were accurately calibrated.')]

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
    require(set(records)=={(g,v,l) for g in range(12) for v in range(2) for l in range(2)}, 'Incomplete coverage')
    def correct(g,v,l):
        r=records[g,v,l]; return r['selected']==r['target']
    cats={}
    for c in ('association','controlled_test','verification'):
        gs=[g for g,r in enumerate(DATA) if r[0]==c]
        cats[c]={'correct_views':sum(correct(g,v,l) for g in gs for v in range(2) for l in range(2)),
                 'fully_correct_groups':sum(all(correct(g,v,l) for v in range(2) for l in range(2)) for g in gs), 'groups':len(gs)}
    full=sum(all(correct(g,v,l) for v in range(2) for l in range(2)) for g in range(12))
    return {'views':len(records),'correct':sum(r['selected']==r['target'] for r in records.values()),
            'supported_claim_correct':sum(r['target']=='TRUE' and r['selected']=='TRUE' for r in records.values()),
            'unsupported_claim_correct':sum(r['target']=='FALSE' and r['selected']=='FALSE' for r in records.values()),
            'unsupported_claim_accepted':sum(r['target']=='FALSE' and r['selected']=='TRUE' for r in records.values()),
            'ties':sum(r['selected'] is None for r in records.values()),
            'fully_correct_groups':full,'operational_target_met':full>=10,'categories':cats}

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
        expected={'correct':(48,12,0,0),'yes':(24,0,24,0),'tie':(0,0,0,48)}[mode]
        require((sm['correct'],sm['fully_correct_groups'],sm['unsupported_claim_accepted'],sm['ties'])==expected,'control '+mode)
    print('[PASS] Scope, label balance, layout mapping, scoring and three synthetic controls')

def verify(out, ph, mh):
    require(a.sha(out/'plan.json')==ph and a.sha(out/'manifest.json')==mh,'anchor mismatch')
    require(a.load(out/'manifest.json')==a.inventory(out),'inventory mismatch')
    plan=a.load(out/'plan.json'); require(plan['cases']==cases() and plan['policy']==POLICY and plan['schema']=='selfedit.stage13a.evidence-judgement.v1' and plan['source_sha']==a.sha(Path(__file__)),'frozen protocol')
    require(a.load(out/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph},'approval')
    before=a.load(out/'before.json'); require(before==a.load(out/'after.json'),'state mismatch')
    actual={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(actual==plan['expected_parameters'] and len(actual)==339 and set(before)-set(actual)=={'buffer/model.rotary_emb.inv_freq'},'registry')
    specs=plan['specs']; require(len(specs)==48,'scope'); records={}
    for i,s in enumerate(specs):
        g,l,v=i//4,(i%4)//2,i%2
        require((s['id'],s['group'],s['layout'],s['variant'],s['target'],s['order'])==(i,g,l,v,cases()[g]['answers'][v],['TRUE','FALSE'] if l==0 else ['FALSE','TRUE']),'spec mapping')
        require(0<len(s['ids'])<=512 and len(s['legal'])==2 and len(set(s['legal']))==2 and all(type(t) is int and 0<=t<a.VOCAB for t in s['ids']+s['legal']),'token metadata')
        result=b.score((out/f'view-{i:03d}.f32').read_bytes(),s)
        records[g,v,l]={'target':s['target'],'selected':result['selected']}
    require(summarize(records)==a.load(out/'summary.json'),'summary mismatch')
    status=a.load(out/'status.json'); require(status['status']=='complete' and status['calls']==48 and 0<=status['peak_reserved']<=6*2**30,'status')
    require(set(a.inventory(out))=={'plan.json','release.json','before.json','after.json','summary.json','status.json','stage13a.py'}|{f'view-{i:03d}.f32' for i in range(48)},'coverage')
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
    "schema": "selfedit.stage13a.evidence-judgement.v1",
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
    OUT / "stage13a.py"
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
    print("STAGE 13A COMPLETE")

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
