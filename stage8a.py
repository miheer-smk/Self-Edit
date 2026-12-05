"""Stage 8A: fixed observational hidden-state measurement, no weight edits."""
import argparse, json, hashlib, os, random, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import stage7a as a
import stage7b as b
import numpy as np
DEV=a.DEV
OUT=DEV/'evidence'/'SELF-EDIT-Stage8A-observation56-v1'
PARENT=DEV/'evidence'/'SELF-EDIT-Stage7B-weakness36-v1'
SCOPE=ROOT/'docs'/'Stage8A_Protocol.json'
BASE='fa777a198d2dae78820293e00d6619a4399a602a'
SCOPE_SHA='35a9f5232363706f85668d9ec6bb97a63d317b2c47e3ed9898481f0d635c16e4'
PARENT_PLAN='1812a0fd109acb9f682c66e6737c61c6f9a5d7bee0bfdecd386bd90e4abb7e0b'
PARENT_MANIFEST='aa3577a1db959be076661756c252da8fd74991874b493b2a91685e664ff830d0'
PARENT_SOURCE='357e1ac6e0af9d444e83c65c7428a9f3b01b5d311a46fcd92056ef516e6bfcb8'
FAMILIES=(1,8,11,12,16,7,9)
TASKS=[2*f+v for f in FAMILIES for v in range(2)]
VIEWS=[4*t+k for t in TASKS for k in range(4)]
SHAPE=(29,1536); ACTION='APPROVE OBSERVATION56'; SCHEMA='selfedit.observation56.v1'
require=a.require; save=a.save; load=a.load; sha=a.sha

def scope_check(path):
    require(sha(path)==SCOPE_SHA,'scope digest')
    s=json.loads(path.read_text(encoding='utf-8-sig'))
    require(s['tasks']==TASKS and s['views']==VIEWS and s['parent_commit']=='fea84d22881b84c2b8fe897403111af7da49814f' and s['parent_plan_sha256']==PARENT_PLAN and s['parent_manifest_sha256']==PARENT_MANIFEST and s['weight_modification'] is False and s['planned_forward_calls']==56,'scope contents')
    return s

def distances(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64)
    xx=np.sqrt((x*x).sum(axis=1)); yy=np.sqrt((y*y).sum(axis=1))
    require(np.isfinite(x).all() and np.isfinite(y).all() and (xx>0).all() and (yy>0).all(),'nonfinite or zero representation')
    return 1-np.clip((x*y).sum(axis=1)/(xx*yy),-1,1)

def arrays(raw):
    require(len(raw)==4*SHAPE[0]*SHAPE[1],'representation bytes')
    x=np.frombuffer(raw,dtype='<f4').reshape(SHAPE)
    require(np.isfinite(x).all(),'nonfinite representation')
    return x

def summarize(h,parity):
    require(set(h)==set(VIEWS) and set(parity)==set(VIEWS),'view coverage')
    rows=[]
    for f in FAMILIES:
        i=8*f; contrasts=[distances(h[i+k],h[i+4+k]) for k in range(4)]
        layouts=[distances(h[i+v*4+k],h[i+v*4+k+1]) for v in range(2) for k in (0,2)]
        wordings=[distances(h[i+v*4+k],h[i+v*4+k+2]) for v in range(2) for k in (0,1)]
        rows.append({'family':f,'role':'primary' if f in FAMILIES[:5] else 'control','contrast_mean':np.mean(contrasts,axis=0).tolist(),'layout_mean':np.mean(layouts,axis=0).tolist(),'wording_mean':np.mean(wordings,axis=0).tolist()})
    return {'stage':'8A-observational-development-only','views':56,'exact_logit_matches':sum(parity.values()),'families':rows,'state_indices':['embedding_input']+[f'post_layer_{i:02d}' for i in range(27)]+['final_post_norm'],'interpretation':'Cosine distances are descriptive; premise, option order, token length and position are confounded. No causal attribution.'}

def close(x,y):
    if isinstance(x,float): return isinstance(y,(float,int)) and abs(x-y)<=1e-12
    if isinstance(x,dict): return isinstance(y,dict) and x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list): return isinstance(y,list) and len(x)==len(y) and all(close(i,j) for i,j in zip(x,y))
    return x==y

def selftest():
    require(len(VIEWS)==len(set(VIEWS))==56 and len(TASKS)==14,'scope')
    x=np.ones(SHAPE,dtype='<f4'); y=-x
    require(np.allclose(distances(x,x),0) and np.allclose(distances(x,y),2),'distance')
    h={v:x if v%8<4 else y for v in VIEWS}; s=summarize(h,{v:True for v in VIEWS})
    require(s['exact_logit_matches']==56 and len(s['families'])==7 and all(np.allclose(r['contrast_mean'],2) and np.allclose(r['layout_mean'],0) and np.allclose(r['wording_mean'],0) for r in s['families']),'summary')
    try: arrays(b'bad')
    except ValueError: pass
    else: raise ValueError('invalid vector accepted')
    print('PASS: frozen coverage, distance, family aggregation and vector length')

def parent_check(parent):
    require(sha(ROOT/'stage7b.py')==PARENT_SOURCE,'parent source')
    b.verify(parent,PARENT_PLAN,PARENT_MANIFEST)
    return load(parent/'plan.json')

def verify(root,plan_sha,manifest_sha,parent=PARENT):
    prev=parent_check(parent)
    require(sha(root/'manifest.json')==manifest_sha and load(root/'manifest.json')==a.inventory(root) and not (root/'abort.json').exists(),'manifest/abort')
    plan=load(root/'plan.json'); require(sha(root/'plan.json')==plan_sha and plan['schema']==SCHEMA and plan['scope_sha']==SCOPE_SHA and plan['parent_plan']==PARENT_PLAN and plan['parent_manifest']==PARENT_MANIFEST and plan['base']==BASE and plan['source_sha']==sha(Path(__file__)) and plan['views']==VIEWS and plan['specs']==[prev['specs'][i] for i in VIEWS] and plan['checkpoint_hashes']==prev['checkpoint_hashes'] and plan['expected_parameters']==prev['expected_parameters'] and plan['revision']==prev['revision'] and plan['packages']==prev['packages'],'plan')
    require(load(root/'release.json')=={'plan_sha':plan_sha,'phrase':ACTION+' '+plan_sha},'approval')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'state changed')
    observed={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(observed==prev['expected_parameters'] and len(observed)==339 and set(before)-set(observed)=={'buffer/model.rotary_emb.inv_freq'},'state identity')
    h={}; parity={}
    for i in VIEWS:
        raw=(root/f'view-{i:03d}.f32').read_bytes(); old=(parent/f'view-{i:03d}.f32').read_bytes()
        require(raw==old,'prediction replay mismatch')
        parity[i]=True; h[i]=arrays((root/f'view-{i:03d}.hidden.f32').read_bytes())
    s=summarize(h,parity); require(close(s,load(root/'summary.json')),'summary mismatch')
    status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==56 and 0<=status['peak_reserved']<=6*2**30,'status')
    expected={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{f'view-{i:03d}.{ext}' for i in VIEWS for ext in ('f32','hidden.f32')}
    require(set(a.inventory(root))==expected,'file coverage')
    return s

def run():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); require(not OUT.exists(),'prior evidence exists')
    scope_check(SCOPE)
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    require(head==BASE,'protected commit'); subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    prev=parent_check(PARENT)
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    require(hashes==prev['checkpoint_hashes'] and expected==prev['expected_parameters'] and versions==prev['packages'],'checkpoint/environment')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch,psutil
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    require(a.compile_specs(tok,prev['cases'])==prev['specs'],'tokenization replay')
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    admission(); plan={'schema':SCHEMA,'scope_sha':SCOPE_SHA,'base':head,'source_sha':sha(Path(__file__)),'parent_plan':PARENT_PLAN,'parent_manifest':PARENT_MANIFEST,'views':VIEWS,'specs':[prev['specs'][i] for i in VIEWS],'checkpoint_hashes':hashes,'expected_parameters':expected,'revision':p.REVISION,'packages':versions,'max_calls':56,'measurement':'final-token returned hidden states; no interventions'}
    key=a.digest(plan); print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'approval required')
    admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); start=time.perf_counter(); h={}; parity={}; calls=0
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'load/architecture'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        for i in VIEWS:
            sp=prev['specs'][i]
            with torch.inference_mode():
                x=torch.tensor([sp['ids']],dtype=torch.long,device='cuda:0'); calls+=1
                output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=True,output_attentions=False)
                require(tuple(output.logits.shape)==(1,1,a.VOCAB) and len(output.hidden_states)==29,'output structure')
                raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes()
                require(all(tuple(t.shape)==(1,len(sp['ids']),1536) for t in output.hidden_states),'hidden state shape')
                hr=torch.stack([t[0,-1] for t in output.hidden_states]).float().cpu().numpy().astype('<f4',copy=False).tobytes()
                del output
            torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM')
            with (OUT/f'view-{i:03d}.f32').open('xb') as f: f.write(raw)
            with (OUT/f'view-{i:03d}.hidden.f32').open('xb') as f: f.write(hr)
            require(raw==(PARENT/f'view-{i:03d}.f32').read_bytes(),'instrumented logits differ from prior baseline; stop')
            h[i]=arrays(hr); parity[i]=True
            if calls%8==0: print(f'Completed {calls}/56 views',flush=True)
        after=canary._state(model); require(before==after,'state changed'); save(OUT/'after.json',after)
        s=summarize(h,parity); save(OUT/'summary.json',s); save(OUT/'status.json',{'status':'complete','calls':calls,'seconds':time.perf_counter()-start,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        save(OUT/'manifest.json',a.inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor)
        print('STAGE8A COMPLETE'); print('Exact prediction vectors: 56/56'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'calls':calls,'completed_views':len(h)}); raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['selftest','run','verify']); cli.add_argument('root',nargs='?',type=Path); cli.add_argument('plan',nargs='?'); cli.add_argument('manifest',nargs='?'); cli.add_argument('--parent',type=Path,default=PARENT); args=cli.parse_args()
    if args.mode=='selftest': selftest()
    elif args.mode=='run': run()
    else:
        s=verify(args.root,args.plan,args.manifest,args.parent); print('PASS: evidence replay',s['views'],s['exact_logit_matches'])
