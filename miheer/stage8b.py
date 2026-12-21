"""Stage 8B: matched premise/layout input experiment; no internal interventions."""
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import stage7a as a
import stage7b as b
import stage8a as c
import numpy as np
DEV=a.DEV
OUT=DEV/'evidence'/'SELF-EDIT-Stage8B-matched112-v1'
PARENT=c.OUT; GRAND=c.PARENT
BASE='9e2611b153e45fe1b113bd012e0789af7005630a'
PPLAN='f4e54f07a1e9b9e3240e696b1714ec9fb477c72c1f801a2271c7588df2483cf2'
PMAN='f282477456d4ca3dbe5677f068944bce74df8ed25b762768d81270b1c90e1919'
PSOURCE='d2d93bf1b8784988c79e123a3f3b85bfc39835e195fd420af4bc6f9e9d4decab'
ASOURCE='55e94072d639d1b53910cfdbc7b6b0b4eb79b4de4f2658b1c0da58d33815dcdd'
FAMILIES=c.FAMILIES; N=112; MAX_BYTES=75_000_000
SCHEMA='selfedit.matched-premise112.v1'; ACTION='APPROVE MATCHED112'
require=a.require; save=a.save; load=a.load; sha=a.sha
POLICY={'families':list(FAMILIES),'wordings':2,'layouts':4,'premises':2,'max_calls':N,'max_sequence':256,'weight_changes':False,'internal_interventions':False,'purpose':'exploratory controlled input effect, not internal causal attribution'}

def design():
    out=[]
    for f in FAMILIES:
        group,context,q0,q1,options,premises,answers=b.FAMILIES[f]
        require(answers==[0,1] and len(set(options))==4,'family structure')
        order=list(range(4)); random.Random(820260+f).shuffle(order)
        for q,question in enumerate((q0,q1)):
            for l in range(4):
                layout=order[l:]+order[:l]
                suffix='\n'+question+'\n'+'\n'.join(f'{label}. {options[j]}' for label,j in zip('ABCD',layout))+'\nReply with exactly one letter: A, B, C, or D.'
                for v in (0,1):
                    out.append({'id':len(out),'family':f,'role':'primary' if f in FAMILIES[:5] else 'control','group':group,'wording':q,'layout':l,'variant':v,'target':answers[v],'order':layout,'prompt':context.format(p=premises[v])+suffix})
    require(len(out)==N,'design count')
    return out

def compile_specs(tok):
    result=[]
    for row in design():
        text=tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':row['prompt']}],tokenize=False,add_generation_prompt=True)
        ids=tok.encode(text,add_special_tokens=False); legal=[]
        for label in 'ABCD':
            ts=tok.encode(label,add_special_tokens=False)
            require(len(ts)==1 and tok.encode(text+label,add_special_tokens=False)==ids+ts and tok.decode(ts)==label,'token boundary')
            legal+=ts
        result.append(dict(row,text=text,ids=ids,legal=legal))
    validate_specs(result)
    return result

def validate_specs(specs):
    require(len(specs)==N,'spec count')
    for s,row in zip(specs,design(),strict=True):
        require(set(s)==set(row)|{'text','ids','legal'} and all(s[k]==v for k,v in row.items()),'design drift')
        require(isinstance(s['text'],str) and s['prompt'] in s['text'],'rendered prompt')
        require(1<=len(s['ids'])<=256 and len(s['legal'])==len(set(s['legal']))==4 and all(type(t) is int and 0<=t<a.VOCAB for t in s['ids']+s['legal']),'token IDs')
    for x,y in zip(specs[::2],specs[1::2],strict=True):
        require(x['order']==y['order'] and x['legal']==y['legal'] and x['ids']!=y['ids'],'matched pair')

def score(raw,s):
    # Semantic option 0 and option 1 remain fixed across premise variants.
    order=s['order']; target=s['target']; remap=[target]+[j for j in range(4) if j!=target]
    r=a.score(raw,{'legal':s['legal'],'order':[remap.index(j) for j in order]})
    x=np.frombuffer(raw,dtype='<f4'); logits=[float(x[s['legal'][order.index(j)]]) for j in range(4)]
    r['selected']=None if r['selected'] is None else remap[r['selected']]
    r['semantic_logits']=logits; r['preference_1_minus_0']=logits[1]-logits[0]
    return r

def summarize(specs,rows):
    require(len(rows)==len(specs)==N,'row coverage')
    families=[]
    for f in FAMILIES:
        ids=[i for i,s in enumerate(specs) if s['family']==f]; pairs=[]
        for i,j in zip(ids[::2],ids[1::2],strict=True):
            r,t=rows[i],rows[j]
            delta=t['preference_1_minus_0']-r['preference_1_minus_0']
            pairs.append({'wording':specs[i]['wording'],'layout':specs[i]['layout'],'selected':[r['selected'],t['selected']],'correct':[r['correct'],t['correct']],'premise_effect':delta})
        families.append({'family':f,'role':specs[ids[0]]['role'],'views':len(ids),'correct_views':sum(rows[i]['correct'] for i in ids),'both_correct_pairs':sum(all(p['correct']) for p in pairs),'positive_premise_effect_pairs':sum(p['premise_effect']>0 for p in pairs),'same_semantic_answer_pairs':sum(p['selected'][0] is not None and p['selected'][0]==p['selected'][1] for p in pairs),'mean_premise_effect':sum(p['premise_effect'] for p in pairs)/len(pairs),'pairs':pairs})
    groups={}
    for role in ('primary','control'):
        rs=[f for f in families if f['role']==role]; groups[role]={'families':len(rs),'views':sum(f['views'] for f in rs),'pairs':sum(len(f['pairs']) for f in rs),'correct_views':sum(f['correct_views'] for f in rs),'both_correct_pairs':sum(f['both_correct_pairs'] for f in rs),'positive_premise_effect_pairs':sum(f['positive_premise_effect_pairs'] for f in rs),'same_semantic_answer_pairs':sum(f['same_semantic_answer_pairs'] for f in rs),'mean_family_premise_effect':sum(f['mean_premise_effect'] for f in rs)/len(rs)}
    return {'stage':'8B-exploratory-input-contrast','views':N,'pairs':N//2,'correct_views':sum(r['correct'] for r in rows),'ties':sum(r['tie'] for r in rows),'unrestricted_correct':sum(r['unrestricted_correct'] for r in rows),'groups':groups,'families':families,'interpretation':'Matched prompt-level effects only; no internal causal localization or repair claim.'}

def selftest():
    ds=design(); require(len({r['prompt'] for r in ds})==N,'duplicate prompt')
    for f in FAMILIES:
        for q in (0,1):
            for v in (0,1):
                ss=[s for s in ds if (s['family'],s['wording'],s['variant'])==(f,q,v)]
                require(sorted(s['order'].index(v) for s in ss)==[0,1,2,3],'label balance')
    for x,y in zip(ds[::2],ds[1::2],strict=True):
        require(x['order']==y['order'] and x['prompt'].split('\n',1)[1]==y['prompt'].split('\n',1)[1],'matched suffix')
    rows=[]
    for s in ds:
        s['legal']=[10,11,12,13]; x=np.zeros(a.VOCAB,dtype='<f4'); x[s['legal'][s['order'].index(s['target'])]]=2
        rows.append(score(x.tobytes(),s))
    totals=summarize(ds,rows)
    require(totals['correct_views']==N and all(f['both_correct_pairs']==8 and f['mean_premise_effect']==4 for f in totals['families']),'positive control')
    for s in ds:
        x=np.zeros(a.VOCAB,dtype='<f4'); x[s['legal'][s['order'].index(0)]]=2
        rows[s['id']]=score(x.tobytes(),s)
    totals=summarize(ds,rows); require(totals['correct_views']==56 and all(f['same_semantic_answer_pairs']==8 and f['mean_premise_effect']==0 for f in totals['families']),'constant response control')
    print('PASS: matched suffixes, balanced labels, semantic mapping, signed premise effect and constant-response control')

def parent_check(parent=PARENT,grand=GRAND):
    require(sha(ROOT/'stage8a.py')==PSOURCE and sha(ROOT/'stage7a.py')==ASOURCE,'parent source')
    c.verify(parent,PPLAN,PMAN,grand)
    return load(parent/'plan.json')

def prior_map(grand):
    p=load(grand/'plan.json'); result={}
    for i,s in enumerate(p['specs']):
        key=tuple(s['ids']); raw=(grand/f'view-{i:03d}.f32').read_bytes()
        require(key not in result or result[key]==raw,'prior duplicate differs'); result[key]=raw
    return result

def freeze(prev,specs):
    return {'schema':SCHEMA,'base':BASE,'source_sha':sha(Path(__file__)),'parent_plan':PPLAN,'parent_manifest':PMAN,'policy':POLICY,'revision':prev['revision'],'checkpoint_hashes':prev['checkpoint_hashes'],'expected_parameters':prev['expected_parameters'],'packages':prev['packages'],'specs':specs}

def verify(root,plan_sha,manifest_sha,parent=PARENT,grand=GRAND,tok=None):
    prev=parent_check(parent,grand)
    require(sha(root/'manifest.json')==manifest_sha and load(root/'manifest.json')==a.inventory(root) and not (root/'abort.json').exists(),'manifest/abort')
    plan=load(root/'plan.json'); specs=plan['specs']; validate_specs(specs)
    require(sha(root/'plan.json')==plan_sha and plan==freeze(prev,specs),'plan mismatch')
    if tok is not None: require(specs==compile_specs(tok),'token replay')
    require(load(root/'release.json')=={'plan_sha':plan_sha,'phrase':ACTION+' '+plan_sha},'approval')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'state changed')
    observed={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(observed==prev['expected_parameters'] and len(observed)==339 and set(before)-set(observed)=={'buffer/model.rotary_emb.inv_freq'},'state identity')
    old=prior_map(grand); rows=[]; overlaps=0
    for i,s in enumerate(specs):
        raw=(root/f'view-{i:03d}.f32').read_bytes(); key=tuple(s['ids'])
        if key in old: require(raw==old[key],'overlapping baseline mismatch'); overlaps+=1
        rows.append(score(raw,s))
    totals=summarize(specs,rows); totals['exact_prior_overlaps']=overlaps
    require(c.close(totals,load(root/'summary.json')),'summary mismatch')
    status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==N and 0<=status['peak_reserved']<=6*2**30,'status')
    expected={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{f'view-{i:03d}.f32' for i in range(N)}
    require(set(a.inventory(root))==expected and sum(p.stat().st_size for p in root.iterdir() if p.is_file())<=MAX_BYTES,'file coverage/size')
    return totals

def run():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); require(not OUT.exists(),'prior evidence exists')
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(); require(head==BASE,'protected commit')
    subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    prev=parent_check(); snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    require(hashes==prev['checkpoint_hashes'] and expected==prev['expected_parameters'] and versions==prev['packages'],'checkpoint/environment')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch,psutil
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    oldplan=load(GRAND/'plan.json'); require(a.compile_specs(tok,oldplan['cases'])==oldplan['specs'],'prior tokenizer replay')
    specs=compile_specs(tok); old=prior_map(GRAND)
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    admission(); plan=freeze(prev,specs); key=a.digest(plan)
    print('Matched pairs:',N//2,'; prior identical input count:',sum(tuple(s['ids']) in old for s in specs),flush=True)
    print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'approval required')
    admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); start=time.perf_counter(); calls=0; rows=[]; overlaps=0
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'load/architecture'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        for i,s in enumerate(specs):
            with torch.inference_mode():
                x=torch.tensor([s['ids']],dtype=torch.long,device='cuda:0'); calls+=1
                output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                require(tuple(output.logits.shape)==(1,1,a.VOCAB),'logit shape'); raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes(); del output
            torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM cap')
            k=tuple(s['ids'])
            if k in old: require(raw==old[k],'prior exact input mismatch'); overlaps+=1
            with (OUT/f'view-{i:03d}.f32').open('xb') as stream: stream.write(raw)
            rows.append(score(raw,s))
            if calls%16==0: print(f'Completed {calls}/{N} views',flush=True)
        after=canary._state(model); require(before==after,'registered state changed'); save(OUT/'after.json',after)
        totals=summarize(specs,rows); totals['exact_prior_overlaps']=overlaps
        save(OUT/'summary.json',totals); save(OUT/'status.json',{'status':'complete','calls':calls,'seconds':time.perf_counter()-start,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        save(OUT/'manifest.json',a.inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor,tok=tok)
        print(json.dumps({k:v for k,v in totals.items() if k!='families'},indent=2)); print('STAGE8B COMPLETE'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'calls':calls,'completed_views':len(rows)}); raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['selftest','run','verify']); cli.add_argument('root',nargs='?',type=Path); cli.add_argument('plan',nargs='?'); cli.add_argument('manifest',nargs='?'); args=cli.parse_args()
    if args.mode=='selftest': selftest()
    elif args.mode=='run': run()
    else:
        s=verify(args.root,args.plan,args.manifest); print('PASS: matched evidence replay',s['views'],s['pairs'])
