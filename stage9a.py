"""Stage 9A: fixed externally controlled computation-dependence diagnostic.
No training, parameter updates, persistent edits, adaptive search or repair.
"""
import argparse, contextlib, json, os, random, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import stage7a as a
import stage8a as c
import stage8b as b
import numpy as np
DEV=a.DEV
OUT=DEV/'evidence'/'SELF-EDIT-Stage9A-dependence128-v1'
BASE='ade323493ed94e547bca8cb44693ff261030d4e6'
PPLAN='1d8d649f596dfc1d83bcc18dddb85853aad408b721fad2692a05cb901dd1add0'
PMAN='557314fe47718822fb275223d8e43a8a7524f96da12a451987c5843e65c934a4'
PSOURCE='af5eaff2edf72cc5b17383bd9ff5990d30c66a848f7848949708a8388b534eb7'
ACTION='APPROVE DEPENDENCE128'
FAMILIES=(1,11,12,9)
CONDITIONS=('baseline','sham','bypass10','bypass21')
POLICY={'families':list(FAMILIES),'wording':0,'layouts':4,'conditions':list(CONDITIONS),'blocks':{'sham':21,'bypass10':10,'bypass21':21},'max_calls':128,'weight_changes':False,'training':False,'adaptive_search':False,'purpose':'fixed exploratory computation-dependence evaluation; not repair or optimization'}
require=a.require; load=a.load; save=a.save; sha=a.sha

def scope(plan):
    ss=[s for s in plan['specs'] if s['family'] in FAMILIES and s['wording']==0]
    require(len(ss)==32 and len({s['id'] for s in ss})==32,'scope coverage')
    for x,y in zip(ss[::2],ss[1::2],strict=True):
        require(x['family']==y['family'] and x['layout']==y['layout'] and x['variant']==0 and y['variant']==1 and x['order']==y['order'],'pair scope')
    return ss

def filename(s,condition): return f"view-{s['id']:03d}-{condition}.f32"

def freeze(parent):
    return {'schema':'selfedit.fixed-dependence128.v1','base':BASE,'source_sha':sha(Path(__file__)),'parent_plan':PPLAN,'parent_manifest':PMAN,'policy':POLICY,'revision':parent['revision'],'checkpoint_hashes':parent['checkpoint_hashes'],'expected_parameters':parent['expected_parameters'],'packages':parent['packages'],'specs':scope(parent)}

def parent_check(parent=b.OUT,obs=b.PARENT,grand=b.GRAND):
    require(sha(ROOT/'stage8b.py')==PSOURCE,'parent source')
    b.verify(parent,PPLAN,PMAN,obs,grand)
    return load(parent/'plan.json')

def summarize(specs,records):
    require(set(records)=={(s['id'],k) for s in specs for k in CONDITIONS},'score coverage')
    result=[]
    for f in FAMILIES:
        ss=[s for s in specs if s['family']==f]; require(len(ss)==8,'family coverage')
        ref=[records[s['id'],'baseline'] for s in ss]
        def effects(rows): return [y['preference_1_minus_0']-x['preference_1_minus_0'] for x,y in zip(rows[::2],rows[1::2],strict=True)]
        base_effect=effects(ref)
        for k in CONDITIONS:
            rr=[records[s['id'],k] for s in ss]; eff=effects(rr)
            result.append({'family':f,'condition':k,'views':8,'correct':sum(r['correct'] for r in rr),'both_correct_pairs':sum(x['correct'] and y['correct'] for x,y in zip(rr[::2],rr[1::2],strict=True)),'positive_premise_pairs':sum(v>0 for v in eff),'mean_premise_effect':sum(eff)/4,'mean_effect_change_from_baseline':sum(x-y for x,y in zip(eff,base_effect,strict=True))/4,'baseline_correct_to_incorrect':sum(x['correct'] and not y['correct'] for x,y in zip(ref,rr,strict=True)),'ties':sum(r['tie'] for r in rr),'unrestricted_legal':sum(r['unrestricted_legal'] for r in rr)})
    return {'stage':'9A-fixed-dependence-development','views':32,'calls':128,'baseline_parity':32,'sham_parity':32,'families':result,'interpretation':'Transient whole-block bypass tests dependence on intact computation; distribution shift prevents defect localization, sufficiency or repair claims.'}

@contextlib.contextmanager
def diagnostic_hook(layer,mode):
    import torch
    require(mode in ('sham','bypass'),'hook mode')
    captures=[]; count=[0]
    def pre(module,args,kwargs):
        require(not captures and count[0]==0,'unexpected pre-hook count')
        x=args[0] if args else kwargs.get('hidden_states')
        require(isinstance(x,torch.Tensor) and x.ndim==3,'unexpected input')
        captures.append(x.detach().clone())
    def post(module,args,kwargs,output):
        require(len(captures)==1 and count[0]==0,'unexpected post-hook count')
        x=captures.pop(); count[0]+=1
        y=output if isinstance(output,torch.Tensor) else output[0] if isinstance(output,tuple) and len(output)==1 else None
        require(isinstance(y,torch.Tensor) and x.shape==y.shape and x.dtype==y.dtype and x.device==y.device,'unexpected decoder output')
        if mode=='sham': return output
        return x if isinstance(output,torch.Tensor) else (x,)
    h1=layer.register_forward_pre_hook(pre,with_kwargs=True)
    try:
        h2=layer.register_forward_hook(post,with_kwargs=True)
        try:
            yield
            require(count[0]==1 and not captures,'hook execution count')
        finally: h2.remove()
    finally: h1.remove()

def verify(root,plan_sha,manifest_sha,parent=b.OUT,obs=b.PARENT,grand=b.GRAND):
    prev=parent_check(parent,obs,grand)
    require(sha(root/'manifest.json')==manifest_sha and load(root/'manifest.json')==a.inventory(root) and not (root/'abort.json').exists(),'manifest/abort')
    plan=load(root/'plan.json'); require(sha(root/'plan.json')==plan_sha and plan==freeze(prev),'plan identity')
    require(load(root/'release.json')=={'plan_sha':plan_sha,'phrase':ACTION+' '+plan_sha},'approval')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'registered state changed')
    observed={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(observed==prev['expected_parameters'] and len(observed)==339 and set(before)-set(observed)=={'buffer/model.rotary_emb.inv_freq'},'state identity')
    records={}
    for s in plan['specs']:
        old=(parent/f"view-{s['id']:03d}.f32").read_bytes()
        for k in CONDITIONS:
            raw=(root/filename(s,k)).read_bytes()
            if k in ('baseline','sham'): require(raw==old,'exact baseline/sham parity')
            records[s['id'],k]=b.score(raw,s)
    totals=summarize(plan['specs'],records); require(c.close(totals,load(root/'summary.json')),'summary mismatch')
    status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==128 and 0<=status['peak_reserved']<=6*2**30,'status')
    expected={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{filename(s,k) for s in plan['specs'] for k in CONDITIONS}
    require(set(a.inventory(root))==expected and sum(p.stat().st_size for p in root.iterdir() if p.is_file())<82_000_000,'file coverage/size')
    return totals

# Separate selftest for complete scoring and hook cleanup.
def test():
    import torch
    class Toy(torch.nn.Module):
        def forward(self,hidden_states): return hidden_states*2
    class TupleToy(torch.nn.Module):
        def forward(self,hidden_states): return (hidden_states*2,)
    x=torch.ones(1,2,3); m=Toy(); t=TupleToy()
    with diagnostic_hook(m,'sham'): require(torch.equal(m(x),2*x),'sham')
    with diagnostic_hook(m,'bypass'): require(torch.equal(m(hidden_states=x),x),'bypass')
    with diagnostic_hook(t,'bypass'): require(torch.equal(t(x)[0],x),'tuple bypass')
    require(torch.equal(m(x),2*x) and not m._forward_hooks and not m._forward_pre_hooks and not t._forward_hooks and not t._forward_pre_hooks,'cleanup')
    try:
        with diagnostic_hook(m,'bypass'): raise RuntimeError('test abort')
    except RuntimeError: pass
    require(not m._forward_hooks and not m._forward_pre_hooks,'abort cleanup')
    specs=scope({'specs':b.design()}); rr={}
    for s in specs:
        sp=dict(s,legal=[10,11,12,13]); good=np.zeros(a.VOCAB,dtype='<f4'); good[sp['legal'][sp['order'].index(sp['target'])]]=2
        bad=np.zeros(a.VOCAB,dtype='<f4'); bad[sp['legal'][sp['order'].index(0)]]=2
        for k in CONDITIONS: rr[s['id'],k]=b.score((bad if k=='bypass21' else good).tobytes(),sp)
    totals=summarize(specs,rr)
    require(all(r['correct']==(4 if r['condition']=='bypass21' else 8) and r['mean_effect_change_from_baseline']==(-4 if r['condition']=='bypass21' else 0) for r in totals['families']),'score control')
    print('PASS: fixed scope, sham/bypass semantics, exception cleanup, synthetic score control')

def run():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); require(not OUT.exists(),'prior evidence exists')
    require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASE,'protected commit')
    subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    prev=parent_check(); snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    require(hashes==prev['checkpoint_hashes'] and expected==prev['expected_parameters'] and versions==prev['packages'],'checkpoint/environment')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch,psutil
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    require(b.compile_specs(tok)==prev['specs'],'tokenizer parity')
    plan=freeze(prev); specs=plan['specs']
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    admission(); key=a.digest(plan); print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'approval required')
    admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); start=time.perf_counter(); calls=0; records={}
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'load/architecture'); model.eval().requires_grad_(False)
        layers=model.model.layers; require(len(layers)==28,'decoder count')
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        # Complete each condition across all fixed views; fail before any intervention if baseline or sham fails.
        for k in CONDITIONS:
            for s in specs:
                old=(b.OUT/f"view-{s['id']:03d}.f32").read_bytes()
                ctx=contextlib.nullcontext() if k=='baseline' else diagnostic_hook(layers[POLICY['blocks'][k]],'sham' if k=='sham' else 'bypass')
                with torch.inference_mode(),ctx:
                    x=torch.tensor([s['ids']],dtype=torch.long,device='cuda:0'); calls+=1
                    output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                    require(tuple(output.logits.shape)==(1,1,a.VOCAB),'logit shape'); raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes(); del output
                torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM cap')
                if k in ('baseline','sham'): require(raw==old,'baseline/sham mismatch')
                records[s['id'],k]=b.score(raw,s)
                with (OUT/filename(s,k)).open('xb') as stream: stream.write(raw)
            require(before==canary._state(model),'state changed after condition')
            print(f'Completed {k}: {calls}/128 calls',flush=True)
        after=canary._state(model); require(before==after,'registered state changed'); save(OUT/'after.json',after)
        totals=summarize(specs,records); save(OUT/'summary.json',totals); save(OUT/'status.json',{'status':'complete','calls':calls,'seconds':time.perf_counter()-start,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        save(OUT/'manifest.json',a.inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor)
        print(json.dumps(totals,indent=2)); print('STAGE9A COMPLETE'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'calls':calls,'completed_vectors':len(records)}); raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['selftest','run','verify']); cli.add_argument('root',nargs='?',type=Path); cli.add_argument('plan',nargs='?'); cli.add_argument('manifest',nargs='?'); args=cli.parse_args()
    if args.mode=='selftest': test()
    elif args.mode=='run': run()
    else:
        s=verify(args.root,args.plan,args.manifest); print('PASS: evidence replay',s['views'],s['calls'])
