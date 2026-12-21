"""Stage 7A: fixed, read-only development behavioural baseline (Qwen 1.5B)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEV = Path(r'E:\SELF-EDIT-Dev')
OUT = DEV / 'evidence' / 'SELF-EDIT-Stage7A-behavior24-v1'
BASE = 'ce4fb19ed81cbc712968308944c2b0963cbcef2c'
PARENT_PLAN = 'a0649b869b3a300556ff10b0d8d9beb9f2589c973ba7b5f9f246ff0a9f5b2517'
PARENT_MANIFEST = '446df8a88cc3cf31f0c40ee15c4ea8947a0e6d17bad8981b0ee757817e32ed5b'
ACTION = 'APPROVE BEHAVIOR24'
VOCAB = 151936
LABELS = 'ABCD'
SCHEMA = 'selfedit.behavior24.v1'
# Each row: two independently worded questions; correct option first, then foils.
DATA = {
 'knowledge': [
 ('Which organ pumps blood through the human body?', 'What organ drives blood circulation in humans?', 'Heart', 'Liver', 'Lungs', 'Stomach'),
 ('Which planet is closest to the Sun?', 'Name the innermost planet of the Solar System.', 'Mercury', 'Venus', 'Earth', 'Mars'),
 ('Which material is attracted strongly to an ordinary magnet?', 'Which of these substances is ferromagnetic at room temperature?', 'Iron', 'Glass', 'Wood', 'Copper'),
 ('What gas do plants take in for photosynthesis?', 'Which gas supplies carbon during photosynthesis?', 'Carbon dioxide', 'Helium', 'Nitrogen', 'Oxygen'),
 ('Which instrument measures temperature?', 'Which device is used to determine how hot or cold something is?', 'Thermometer', 'Barometer', 'Compass', 'Ruler'),
 ('Which animal is a mammal?', 'Which of these animals belongs to the mammal group?', 'Dolphin', 'Shark', 'Salmon', 'Octopus'),
 ('What is the main source of energy for Earth\'s climate system?', 'Which source provides most of the energy driving Earth\'s climate?', 'The Sun', 'The Moon', 'Earthquakes', 'Ocean tides'),
 ('Which part of a typical flowering plant absorbs water from the soil?', 'Through which plant structure is soil water normally taken up?', 'Roots', 'Flowers', 'Fruit', 'Petals'),
 ],
 'reading': [
 ('Mira left her umbrella at the library, then walked to the station. Where is her umbrella?', 'After leaving her umbrella in the library, Mira went to the station. Where did she leave it?', 'Library', 'Station', 'Home', 'Shop'),
 ('The museum is closed on Tuesday and opens on Wednesday. Which day can a visitor enter?', 'Visitors cannot enter the museum on Tuesday, but it opens the next day. Which listed day is open?', 'Wednesday', 'Tuesday', 'Monday', 'Sunday'),
 ('Ravi lent his notebook to Leena. Leena put it in her bag. Who has the notebook now?', 'Leena borrowed Ravi\'s notebook and kept it in her bag. Who currently holds it?', 'Leena', 'Ravi', 'A teacher', 'Nobody'),
 ('The train was delayed because heavy rain flooded the tracks. What caused the delay?', 'Flooding from heavy rain prevented the train from running on time. Why was it late?', 'Flooded tracks', 'A broken ticket machine', 'A holiday', 'A missing driver'),
 ('A cafe offers tea and coffee but has run out of tea. Which available drink is mentioned?', 'Tea is sold out at a cafe that still serves coffee. What can a customer order?', 'Coffee', 'Tea', 'Juice', 'Milkshake'),
 ('Nora placed the blue folder inside a drawer and the red folder on a desk. Where is the blue folder?', 'The red folder is on the desk; Nora stored the blue one in a drawer. Find the blue folder.', 'In a drawer', 'On a desk', 'On a shelf', 'In a bag'),
 ('The meeting moved from the hall to the garden because the hall was occupied. Where will the meeting take place?', 'Since the hall is unavailable, the organizers relocated the meeting to the garden. What is the new venue?', 'Garden', 'Hall', 'Office', 'Library'),
 ('A package arrived after Sam had left. Priya signed for it instead. Who signed for the package?', 'Sam was away when the delivery came, so Priya accepted and signed for it. Who signed?', 'Priya', 'Sam', 'The sender', 'A neighbor'),
 ],
 'instruction': [
 ('Choose the word that describes a feeling rather than an object.', 'Which option names an emotion, not a physical thing?', 'Joy', 'Table', 'Pencil', 'Window'),
 ('Choose the sentence written in the past tense.', 'Which sentence describes an action using a past-tense verb?', 'She walked home.', 'She walks home.', 'She will walk home.', 'She is walking home.'),
 ('Choose the item that does not belong in a list of fruits.', 'Which listed item is not a fruit in ordinary culinary usage?', 'Carrot', 'Apple', 'Mango', 'Banana'),
 ('Choose the word opposite in meaning to narrow.', 'Which word is an antonym of narrow?', 'Wide', 'Thin', 'Small', 'Short'),
 ('Choose the sentence that is a question.', 'Which option asks for information?', 'Where is the bus?', 'The bus is here.', 'Wait for the bus.', 'What a long bus!'),
 ('Select the action that would keep a paper document dry in the rain.', 'Which action protects a sheet of paper from rainwater?', 'Put it in a waterproof bag.', 'Leave it outside.', 'Soak it in water.', 'Place it under a dripping tap.'),
 ('Choose the option containing only days of the week.', 'Which list consists entirely of weekday names?', 'Monday, Tuesday, Friday', 'March, April, May', 'Red, green, blue', 'Morning, evening, night'),
 ('Select the polite request rather than a command or a statement.', 'Which sentence politely asks someone to do something?', 'Could you please close the door?', 'Close the door now.', 'The door is open.', 'I closed the door.'),
 ]}

def require(ok, message):
    if not ok: raise ValueError(message)

def encode(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))+'\n').encode('ascii')

def digest(x): return hashlib.sha256(encode(x)).hexdigest()
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, x):
    with path.open('xb') as f: f.write(encode(x))

def load(path):
    b=path.read_bytes(); x=json.loads(b); require(encode(x)==b,'noncanonical '+path.name); return x

def panels():
    out=[]
    for group, entries in DATA.items():
        for j,(q0,q1,*options) in enumerate(entries):
            i=len(out); rng=random.Random(720260+i); foils=[1,2,3]; rng.shuffle(foils)
            order=foils[:]; order.insert(j%4,0)
            shifted=order[1:]+order[:1]
            out.append({'id':i,'group':group,'questions':[q0,q1],'options':options,'orders':[order,shifted]})
    return out

def compile_specs(tok, cases):
    specs=[]
    for c in cases:
        for q in range(2):
            for a in range(2):
                order=c['orders'][a]
                prompt=c['questions'][q]+'\n'+ '\n'.join(f'{l}. {c["options"][k]}' for l,k in zip(LABELS,order))+'\nReply with exactly one letter: A, B, C, or D.'
                rendered=tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
                ids=tok.encode(rendered,add_special_tokens=False); legal=[]
                for label in LABELS:
                    x=tok.encode(label,add_special_tokens=False)
                    require(len(x)==1 and tok.encode(rendered+label,add_special_tokens=False)==ids+x and tok.decode(x)==label,'token boundary')
                    legal.extend(x)
                require(1<=len(ids)<=256 and len(set(legal))==4 and all(0<=v<VOCAB for v in ids+legal),'token admission')
                specs.append({'case':c['id'],'question':q,'layout':a,'order':order,'text':rendered,'ids':ids,'legal':legal})
    return specs

def score(raw, spec):
    import numpy as np
    require(len(raw)==4*VOCAB,'vector length'); x=np.frombuffer(raw,dtype='<f4').astype(np.float64)
    require(np.isfinite(x).all(),'nonfinite logits'); legal=x[spec['legal']]; top=float(legal.max()); winners=np.flatnonzero(legal==top); true=spec['order'].index(0)
    chosen=None if len(winners)!=1 else spec['order'][int(winners[0])]
    best_other=max(float(v) for i,v in enumerate(legal) if i!=true)
    legal_exp=np.exp(legal-top); all_top=float(x.max()); logz=all_top+float(np.log(np.exp(x-all_top).sum()))
    unrestricted=int(x.argmax())
    return {'selected':chosen,'correct':chosen==0,'tie':len(winners)!=1,'unrestricted_top':unrestricted,'unrestricted_correct':bool(unrestricted==spec['legal'][true] and (x==all_top).sum()==1),'unrestricted_legal':unrestricted in spec['legal'],'correct_conditional_probability':float(legal_exp[true]/legal_exp.sum()),'correct_full_probability':float(math.exp(float(legal[true])-logz)),'correct_margin':float(legal[true])-best_other,'top1_margin':float(np.partition(x,-2)[-1]-np.partition(x,-2)[-2]),'vector_sha256':hashlib.sha256(raw).hexdigest()}

def summarize(cases, rows):
    require(len(rows)==len(cases)*4,'view coverage')
    def group(cs):
        rr=[rows[c['id']*4+k] for c in cs for k in range(4)]
        by=[[rows[c['id']*4+k] for k in range(4)] for c in cs]
        return {'tasks':len(cs),'views':len(rr),'reference_correct':sum(v[0]['correct'] for v in by),'correct_views':sum(r['correct'] for r in rr),'all_four_correct':sum(all(r['correct'] for r in v) for v in by),'all_four_consistent':sum(v[0]['selected'] is not None and len({r['selected'] for r in v})==1 for v in by),'ties':sum(r['tie'] for r in rr),'unrestricted_first_token_correct':sum(r['unrestricted_correct'] for r in rr),'unrestricted_first_token_legal':sum(r['unrestricted_legal'] for r in rr),'mean_conditional_probability':sum(r['correct_conditional_probability'] for r in rr)/len(rr),'mean_correct_margin':sum(r['correct_margin'] for r in rr)/len(rr)}
    return {'overall':group(cases),'groups':{g:group([c for c in cases if c['group']==g]) for g in DATA},'chance_expectation':0.25,'forward_calls':len(rows)}

def selftest():
    import numpy as np
    cs=panels(); require(len(cs)==24 and len({q for c in cs for q in c['questions']})==48,'case count')
    for g in DATA:
        for a in range(2): require([sum(c['orders'][a].index(0)==i for c in cs if c['group']==g) for i in range(4)]==[2]*4,'label balance')
    rows=[]
    for c in cs:
        for q in range(2):
            for a in range(2):
                sp={'order':c['orders'][a],'legal':[10,11,12,13]}; x=np.zeros(VOCAB,dtype='<f4'); x[sp['legal'][sp['order'].index(0)]]=2
                rec=score(x.tobytes(),sp); require(rec['correct'] and rec['unrestricted_correct'] and rec['correct_margin']==2,'scoring'); rows.append(rec)
    s=summarize(cs,rows); require(s['overall']['all_four_correct']==24 and s['overall']['correct_views']==96,'summary')
    sp={'order':[2,0,1,3],'legal':[10,11,12,13]}; x=np.zeros(VOCAB,dtype='<f4'); require(score(x.tobytes(),sp)['tie'],'tie handling'); x[10]=3; require(score(x.tobytes(),sp)['selected']==2,'row mapping'); x[99]=4; require(not score(x.tobytes(),sp)['unrestricted_legal'],'illegal unrestricted token')
    print('PASS: panel count, balance, semantic mapping, ties, unrestricted token and summary checks')

def inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='manifest.json'}

def close(a,b):
    if isinstance(a,float): return isinstance(b,(float,int)) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-13)
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return a==b

def verify(root, plan_anchor, manifest_anchor=None):
    if manifest_anchor is not None:
        require(sha(root/'manifest.json')==manifest_anchor and load(root/'manifest.json')==inventory(root),'manifest mismatch')
    require(not (root/'abort.json').exists(),'aborted')
    plan=load(root/'plan.json'); require(sha(root/'plan.json')==plan_anchor and plan['schema']==SCHEMA and plan['cases']==panels() and plan['base']==BASE and plan['parent_plan']==PARENT_PLAN and plan['parent_manifest']==PARENT_MANIFEST,'plan mismatch')
    require(load(root/'release.json')=={'plan_sha':plan_anchor,'phrase':ACTION+' '+plan_anchor},'approval mismatch')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'registered state mismatch')
    observed={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(observed==plan['expected_parameters'] and len(observed)==339 and set(before)-set(observed)=={'buffer/model.rotary_emb.inv_freq'},'checkpoint state mismatch')
    specs=plan['specs']; require(len(specs)==96,'spec count'); rows=[]
    for i,sp in enumerate(specs):
        c=plan['cases'][i//4]; q=(i%4)//2; a=i%2
        require((sp['case'],sp['question'],sp['layout'],sp['order'])==(c['id'],q,a,c['orders'][a]),'spec mapping')
        require(1<=len(sp['ids'])<=256 and len(sp['legal'])==len(set(sp['legal']))==4 and all(type(t) is int and 0<=t<VOCAB for t in sp['ids']+sp['legal']),'spec token validation')
        raw=(root/f'view-{i:03d}.f32').read_bytes(); rec=score(raw,sp)
        require(close(rec,load(root/f'view-{i:03d}.json')),'score replay'); rows.append(rec)
    s=summarize(plan['cases'],rows); require(close(s,load(root/'summary.json')),'summary replay')
    if manifest_anchor is not None:
        status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==96 and 0<=status['peak_reserved']<=6*2**30,'completion')
        expected_files={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{f'view-{i:03d}.{ext}' for i in range(96) for ext in ('json','f32')}
        require(set(inventory(root))==expected_files and sum(p.stat().st_size for p in root.iterdir() if p.is_file())<=80_000_000,'evidence coverage or size')
    return s

def run():
    sys.path.insert(0,str(ROOT))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); require(not OUT.exists(),'previous evidence exists; preserve')
    require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASE,'base commit mismatch')
    subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    parent=DEV/'evidence'/'SELF-EDIT-Stage6C-interface24-v1'
    require(sha(parent/'plan.json')==PARENT_PLAN and sha(parent/'manifest.json')==PARENT_MANIFEST and load(parent/'status.json')['status']=='complete','parent anchors')
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch, psutil, numpy as np
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    cases=panels(); specs=compile_specs(tok,cases)
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    admission()
    plan={'schema':SCHEMA,'base':BASE,'source_sha':sha(Path(__file__)),'parent_plan':PARENT_PLAN,'parent_manifest':PARENT_MANIFEST,'revision':p.REVISION,'checkpoint_hashes':hashes,'expected_parameters':expected,'packages':versions,'cases':cases,'specs':specs,'scope':'read-only development; no edits','max_calls':96}
    key=digest(plan); print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'exact approval required; no model loaded')
    admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); started=time.perf_counter(); rows=[]
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),'load integrity')
        require(all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'architecture'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        for i,sp in enumerate(specs):
            with torch.inference_mode():
                x=torch.tensor([sp['ids']],dtype=torch.long,device='cuda:0'); output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                require(tuple(output.logits.shape)==(1,1,VOCAB),'logit shape'); raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes()
            torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM bound'); rec=score(raw,sp)
            with (OUT/f'view-{i:03d}.f32').open('xb') as f: f.write(raw)
            save(OUT/f'view-{i:03d}.json',rec); rows.append(rec)
            if i%4==3: print(f'Completed task {i//4+1}/24; forward calls {i+1}',flush=True)
        after=canary._state(model); require(before==after,'registered state changed'); save(OUT/'after.json',after)
        totals=summarize(cases,rows); save(OUT/'summary.json',totals); verify(OUT,key)
        save(OUT/'status.json',{'status':'complete','calls':96,'seconds':time.perf_counter()-started,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        save(OUT/'manifest.json',inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor)
        print(json.dumps(totals,indent=2)); print('STAGE7A COMPLETE'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'completed_views':len(rows)}); raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['selftest','run','verify']); cli.add_argument('evidence',nargs='?',type=Path); cli.add_argument('plan',nargs='?'); cli.add_argument('manifest',nargs='?'); args=cli.parse_args()
    if args.mode=='selftest': selftest()
    elif args.mode=='run': run()
    else: print(json.dumps(verify(args.evidence,args.plan,args.manifest),indent=2))
