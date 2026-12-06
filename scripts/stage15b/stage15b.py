"""Fixed, read-only direct numerical response evaluation; no updates or feedback."""
import hashlib, json, math, re, sys, time, zipfile, shutil, subprocess
from pathlib import Path
import struct
ARCHIVE='dd9bb007b1d87f29d63652aceaff33018f96631dcc4656348cd10ac44ab6f3e0'
PLAN='dd848e523ae71d40eeeaa1b98d0fe49b946410d3574c9f810d56d72f61ca9f58'
MANIFEST='5ae0ef4fd5ae26f5328429d77d5fb523931c4285e2fdc3ae49f99553a9a014cd'
BASE='7fb38a2f8bbe10166abdc823018b7dba73827cc1'
GOLD=[90,70,84,75,64,80]
LIMIT=8
VOCAB=151936

def need(v,m):
    if not v: raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def classify(s,gold):
    m=re.fullmatch(r'\s*([0-9]{1,3})(?:\s*%)?\s*',s)
    if m is None or int(m[1])>100:return 'invalid'
    return 'correct' if int(m[1])==gold else 'incorrect'

def parent(path):
    need(sha(path)==ARCHIVE,'Parent archive mismatch')
    with zipfile.ZipFile(path) as z:
        need(digest(z.read('plan.json'))==PLAN and digest(z.read('manifest.json'))==MANIFEST,'Parent anchors')
        m=json.loads(z.read('manifest.json')); need(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(m)|{'manifest.json'},'Parent inventory')
        for k,v in m.items():need(digest(z.read(k))==v,'Parent member '+k)
        p=json.loads(z.read('plan.json')); need(len(p['cases'])==12 and len(p['specs'])==48,'Parent scope')
        historical={i:[] for i in range(12)}
        for s in p['specs']:
            raw=z.read(f"view-{s['id']:03d}.f32"); need(len(raw)==4*VOCAB,'Parent vector')
            vals=[struct.unpack_from('<f',raw,4*t)[0] for t in s['legal']]; need(all(map(math.isfinite,vals)),'Nonfinite')
            historical[s['group']].append(int(vals.count(max(vals))==1 and s['order'][vals.index(max(vals))]==s['target']))
        rows=[]
        for i,c in enumerate(p['cases']):
            need(c['record']==i//2 and c['condition']==('counts_only' if i%2==0 else 'reported_percentage'),'Condition mapping')
            rows.append({'id':i,'record':i//2,'condition':c['condition'],'gold':GOLD[i//2],'historical_correct':sum(historical[i]),'paragraph':c['paragraph']})
        need(sum(r['historical_correct'] for r in rows[::2])==13 and sum(r['historical_correct'] for r in rows[1::2])==24,'Parent score')
        return p,rows

def summary(rows,results):
    need(len(rows)==len(results)==12,'Coverage')
    out={}
    for cond in ('counts_only','reported_percentage'):
        items=[x for r,x in zip(rows,results) if r['condition']==cond]
        out[cond]={s:sum(x['outcome']==s for x in items) for s in ('correct','incorrect','invalid')}
    out['records']=[dict(record=r['record'],condition=r['condition'],historical_correct=r['historical_correct'],direct_response=x['text'],direct_outcome=x['outcome'],termination=x['termination']) for r,x in zip(rows,results)]
    return out

def selftest(path):
    _,r=parent(path)
    for s,g,e in [('90',90,'correct'),(' 90%\n',90,'correct'),('80',90,'incorrect'),('90 percent because...',90,'invalid'),('',90,'invalid'),('101',90,'invalid'),('90\n80',90,'invalid')]:need(classify(s,g)==e,'Parser control')
    a=summary(r,[{'text':str(x['gold']),'outcome':'correct','termination':'eos'} for x in r]);need(a['counts_only']['correct']==6 and a['reported_percentage']['correct']==6,'Summary control')
    print('[PASS] Parent integrity, historical scores, parser and summary controls')

mode=sys.argv[1]; root=Path(sys.argv[2]); archive=Path(sys.argv[3]); run=Path(sys.argv[4]) if len(sys.argv)>4 else None
if mode=='selftest':selftest(archive);sys.exit(0)
need(mode=='run','Mode');selftest(archive)
need(subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==BASE,'Protected checkpoint')
need(not subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip(),'Dirty repository')
sys.path.insert(0,str(root))
import stage7a as a
from stage5 import settings
from selfedit.comparison import protocol as p
from selfedit.native import canary
from transformers import AutoTokenizer,AutoModelForCausalLM
import torch, psutil, numpy as np, random
old,rows=parent(archive);versions=settings()
snapshot=a.DEV/'cache/huggingface/hub'/'models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
hashes,expected=p.checkpoint(snapshot,a.DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
need(hashes==old['checkpoint_hashes'] and expected==old['expected_parameters'] and versions==old['packages'],'Frozen checkpoint or environment mismatch')
tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
for r in rows:
    prompt='Passage: '+r['paragraph']+'\nWhat was the accuracy on the specified test, as a percentage? Reply with only the integer percentage, without explanation.'
    r['prompt']=tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    r['ids']=tok.encode(r['prompt'],add_special_tokens=False);need(0<len(r['ids'])<=512,'Prompt length')
end=tok.eos_token_id;need(type(end) is int and 0<=end<VOCAB,'EOS')
plan={'schema':'selfedit.stage15b.direct-observation.v1','source_sha':sha(Path(__file__)),'parent_archive':ARCHIVE,'checkpoint_hashes':hashes,'expected_parameters':expected,'packages':versions,'rows':rows,'eos':end,'max_new_tokens':LIMIT,'model_frozen':True}

def admission():
    need(torch.cuda.is_available(),'CUDA unavailable');torch.cuda.set_device(0)
    need(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU mismatch')
    ram=psutil.virtual_memory().available/2**30;vram=torch.cuda.mem_get_info(0)[0]/2**30
    print(f'Admission RAM {ram:.3f} GiB; VRAM {vram:.3f} GiB');need(ram>=3.5 and vram>=5,'Insufficient headroom')

admission();out=run/'evidence';need(not out.exists(),'Existing evidence');out.mkdir();write(out/'plan.json',plan);key=sha(out/'plan.json');phrase='APPROVE READOUT12 '+key
print(phrase);need(input('Paste ENTIRE approval line > ').strip()==phrase,'Approval mismatch');admission();write(out/'release.json',{'plan_sha':key,'phrase':phrase});shutil.copyfile(__file__,out/'stage15b.py')
start=time.perf_counter();results=[];calls=0
try:
    random.seed(11);np.random.seed(12);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.75,0);torch.cuda.reset_peak_memory_stats(0)
    model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
    need(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'Load integrity')
    model.eval().requires_grad_(False);before=canary._state(model);p.state_check(before,expected);write(out/'before.json',before)
    for r in rows:
        generated=[];term='limit';steps=[]
        for j in range(LIMIT):
            with torch.inference_mode():
                x=torch.tensor([r['ids']+generated],dtype=torch.long,device='cuda:0');o=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                need(tuple(o.logits.shape)==(1,1,VOCAB),'Logit shape');v=o.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False);del o
            calls+=1;need(np.isfinite(v).all(),'Nonfinite logits');torch.cuda.synchronize(0);need(torch.cuda.max_memory_reserved(0)<=6*2**30,'Memory cap')
            name=f"view-{r['id']:02d}-step-{j:02d}.f32";raw=v.tobytes();(out/name).write_bytes(raw);k=int(v.argmax());tie=int(np.sum(v==v[k]))!=1;steps.append({'file':name,'sha256':digest(raw),'argmax':k,'tie':tie})
            if tie:term='tie';break
            if k==end:term='eos';break
            generated.append(k)
        txt=tok.decode(generated,skip_special_tokens=False);result={'id':r['id'],'tokens':generated,'text':txt,'termination':term,'outcome':classify(txt,r['gold']) if term=='eos' else 'invalid','steps':steps};results.append(result);write(out/f"result-{r['id']:02d}.json",result);print(f"Completed {r['id']+1}/12: {result['outcome']}",flush=True)
    after=canary._state(model);need(before==after,'State changed');write(out/'after.json',after)
    # Reconstruct greedy token decisions from saved vectors, decode again and score.
    replay=[]
    for r in rows:
        x=read(out/f"result-{r['id']:02d}.json");ts=[];term='limit'
        for j,st in enumerate(x['steps']):
            need(st['file']==f"view-{r['id']:02d}-step-{j:02d}.f32",'Step name');raw=(out/st['file']).read_bytes();need(digest(raw)==st['sha256'] and len(raw)==VOCAB*4,'Step integrity');v=np.frombuffer(raw,dtype='<f4');k=int(v.argmax());tie=int(np.sum(v==v[k]))!=1;need(k==st['argmax'] and tie==st['tie'],'Argmax mismatch')
            if tie:term='tie';break
            if k==end:term='eos';break
            ts.append(k)
        need(0<len(x['steps'])<=LIMIT and (term!='limit' or len(x['steps'])==LIMIT),'Step coverage');text=tok.decode(ts,skip_special_tokens=False);need(ts==x['tokens'] and text==x['text'] and term==x['termination'] and x['outcome']==(classify(text,r['gold']) if term=='eos' else 'invalid'),'Replay mismatch');replay.append(x)
    sm=summary(rows,replay);write(out/'summary.json',sm);write(out/'status.json',{'status':'complete','responses':12,'calls':calls,'peak_reserved':torch.cuda.max_memory_reserved(0),'seconds':time.perf_counter()-start});write(out/'manifest.json',{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()});print(json.dumps(sm,indent=2));print('[PASS] Saved-vector replay and unchanged registered state')
except BaseException as e:
    write(out/'abort.json',{'type':type(e).__name__,'error':str(e)[:1500],'calls':calls});raise
