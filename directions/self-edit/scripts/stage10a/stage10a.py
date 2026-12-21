"""Frozen-model external contrast-set robustness evaluation; no edits or interventions."""
import argparse, hashlib, json, os, random, re, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage7a as a
ROOT=Path(__file__).resolve().parent
DEV=a.DEV
OUT=DEV/'evidence'/'SELF-EDIT-Stage10A-BoolQ24-v1'
BASE='94d16283b051e3b739d9816cfc3290ca29b26b19'
PARENT=DEV/'evidence'/'SELF-EDIT-Stage9A-dependence128-v1'
PPLAN='e3743669f6811a1b0ddb7b1a47304cf96d7911377098f4112a7d67d438362f2c'
PMAN='61cb682c51d0cbe07ad47f91a618d875f43c98ecede6b61ac73aa719d4fbbbff'
ACTION='APPROVE EXTERNAL96'; N=24
require=a.require; save=a.save; load=a.load; sha=a.sha
POLICY={'groups':N,'views':96,'max_tokens':512,'selection':'one opposite-label perturbation per distinct paragraph, source-order first eligible perturbation, groups ranked by SHA256 of paragraph; first 24 token-admissible groups','primary':'all four views correct per group','robustness_target':'at least 22 of 24 groups fully correct (operational target, not statistical significance)','model_frozen':True,'interventions':False,'training':False,'adaptive_selection':False}

def candidates(data):
    require(isinstance(data,dict) and isinstance(data.get('data'),list),'data schema')
    out=[]; seen=set()
    for i,r in enumerate(data['data']):
        p,q,g=r.get('paragraph'),r.get('question'),r.get('answer')
        if not isinstance(p,str) or not p.strip() or not isinstance(q,str) or not q.strip() or g not in ('TRUE','FALSE'): continue
        if p in seen: continue
        for j,s in enumerate(r.get('perturbed_questions',[])):
            q2,g2=s.get('perturbed_q'),s.get('answer')
            if isinstance(q2,str) and q2.strip() and q2.strip()!=q.strip() and g2 in ('TRUE','FALSE') and g2!=g:
                out.append({'source_index':i,'perturbation_index':j,'paragraph':p,'questions':[q,q2],'answers':[g,g2]}); seen.add(p); break
    return sorted(out,key=lambda r:(hashlib.sha256(r['paragraph'].encode()).hexdigest(),r['source_index']))

def specs_for(c,tok):
    ss=[]
    for layout,order in enumerate((['TRUE','FALSE'],['FALSE','TRUE'])):
        for v in (0,1):
            prompt='Answer the question based on the passage.\nPassage: '+c['paragraph']+'\nQuestion: '+c['questions'][v]+'\nA. '+('Yes' if order[0]=='TRUE' else 'No')+'\nB. '+('Yes' if order[1]=='TRUE' else 'No')+'\nReply with exactly one letter: A or B.'
            rendered=tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            ids=tok.encode(rendered,add_special_tokens=False)
            if len(ids)>512: return None
            legal=[]
            for label in 'AB':
                t=tok.encode(label,add_special_tokens=False); require(len(t)==1 and tok.encode(rendered+label,add_special_tokens=False)==ids+t and tok.decode(t)==label,'token boundary'); legal+=t
            require(0<len(ids)<=512 and len(set(legal))==2 and all(0<=t<a.VOCAB for t in ids+legal),'token bounds')
            ss.append({'layout':layout,'variant':v,'order':order,'target':c['answers'][v],'text':rendered,'ids':ids,'legal':legal})
    return ss

def select(data,tok):
    cs=[]; ss=[]
    for c in candidates(data):
        rows=specs_for(c,tok)
        if rows is None: continue
        cs.append(c); offset=len(ss); ss.extend(dict(s,group=len(cs)-1,id=offset+i) for i,s in enumerate(rows))
        if len(cs)==N: break
    require(len(cs)==N and len(ss)==4*N,'insufficient eligible external groups')
    return cs,ss

def score(raw,s):
    require(len(raw)==4*a.VOCAB,'logit size'); x=np.frombuffer(raw,dtype='<f4'); require(np.isfinite(x).all(),'nonfinite logits')
    y=[float(x[t]) for t in s['legal']]; j=s['order'].index(s['target']); tie=y[0]==y[1]; pred=None if tie else s['order'][int(y[1]>y[0])]
    unrestricted=int(x.argmax()); return {'selected':pred,'correct':pred==s['target'],'tie':tie,'margin':y[j]-y[1-j],'unrestricted_correct':unrestricted==s['legal'][j] and int((x==x.max()).sum())==1}

def summarize(specs,rows):
    require(len(specs)==len(rows)==4*N,'coverage')
    groups=[rows[i:i+4] for i in range(0,len(rows),4)]; pairs=[rows[i:i+2] for i in range(0,len(rows),2)]
    full=sum(all(r['correct'] for r in g) for g in groups)
    return {'groups':N,'views':4*N,'correct_views':sum(r['correct'] for r in rows),'original_correct':sum(rows[i]['correct'] for i in range(0,len(rows),2)),'perturbation_correct':sum(rows[i]['correct'] for i in range(1,len(rows),2)),'both_correct_pairs':sum(all(r['correct'] for r in p) for p in pairs),'same_semantic_answer_pairs':sum(p[0]['selected'] is not None and p[0]['selected']==p[1]['selected'] for p in pairs),'all_four_correct_groups':full,'ties':sum(r['tie'] for r in rows),'unrestricted_correct':sum(r['unrestricted_correct'] for r in rows),'operational_target_met':full>=22}

def verify(root,ph,mh):
    require(sha(root/'manifest.json')==mh and load(root/'manifest.json')==a.inventory(root) and not (root/'abort.json').exists(),'manifest')
    plan=load(root/'plan.json'); require(sha(root/'plan.json')==ph and plan['policy']==POLICY and plan['base']==BASE and plan['source_sha']==sha(Path(__file__)),'plan')
    require(load(root/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph},'approval')
    require(len(plan['cases'])==N and len(plan['specs'])==4*N,'scope')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'state equality')
    actual={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}; require(actual==plan['expected_parameters'] and len(actual)==339 and set(before)-set(actual)=={'buffer/model.rotary_emb.inv_freq'},'registry')
    for i,s in enumerate(plan['specs']):
        c=plan['cases'][i//4]; l=(i%4)//2; v=i%2
        require((s['id'],s['group'],s['layout'],s['variant'],s['target'],s['order'])==(i,i//4,l,v,c['answers'][v],['TRUE','FALSE'] if l==0 else ['FALSE','TRUE']),'spec mapping')
        require(0<len(s['ids'])<=512 and len(set(s['legal']))==2 and all(type(t) is int and 0<=t<a.VOCAB for t in s['ids']+s['legal']),'token metadata')
    totals=summarize(plan['specs'],[score((root/f'view-{i:03d}.f32').read_bytes(),s) for i,s in enumerate(plan['specs'])]); require(totals==load(root/'summary.json'),'summary replay')
    status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==4*N and 0<=status['peak_reserved']<=6*2**30,'status')
    require(set(a.inventory(root))=={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{f'view-{i:03d}.f32' for i in range(4*N)},'coverage'); return totals

def selftest():
    data={'data':[{'paragraph':'P'+str(i),'question':'Q','answer':'TRUE','perturbed_questions':[{'perturbed_q':'Q2','answer':'FALSE'}]} for i in range(30)]}
    class Tok:
        def apply_chat_template(self,msg,**kw): return msg[-1]['content']+'\n'
        def encode(self,s,**kw): return [ord(c) for c in s]
        def decode(self,ts): return ''.join(map(chr,ts))
    cs,ss=select(data,Tok()); require(len(cs)==24 and [s['id'] for s in ss]==list(range(96)),'scope')
    good=[]; constant=[]
    for s in ss:
        x=np.zeros(a.VOCAB,dtype='<f4'); x[s['legal'][s['order'].index(s['target'])]]=2; good.append(score(x.tobytes(),s))
        x.fill(0); x[s['legal'][s['order'].index('TRUE')]]=2; constant.append(score(x.tobytes(),s))
    require(summarize(ss,good)['all_four_correct_groups']==24,'positive control'); r=summarize(ss,constant); require(r['correct_views']==48 and r['same_semantic_answer_pairs']==48 and r['all_four_correct_groups']==0,'constant control')
    print('PASS: external selection, balanced layouts, semantic mapping, scoring and constant-answer control')

def run(data_path,revision):
    require(re.fullmatch('[0-9a-f]{40}',revision),'dataset revision'); require(not OUT.exists(),'existing evidence')
    require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASE,'protected checkpoint'); subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    require(sha(PARENT/'plan.json')==PPLAN and sha(PARENT/'manifest.json')==PMAN and load(PARENT/'status.json')['status']=='complete','parent anchors')
    prev=load(PARENT/'plan.json'); data=json.loads(data_path.read_bytes())
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json'); require(hashes==prev['checkpoint_hashes'] and expected==prev['expected_parameters'] and versions==prev['packages'],'checkpoint/environment')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch,psutil
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True); cs,ss=select(data,tok)
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0); require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission'); ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30; print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    plan={'schema':'selfedit.external-boolq24.v1','base':BASE,'source_sha':sha(Path(__file__)),'parent_plan':PPLAN,'parent_manifest':PMAN,'policy':POLICY,'dataset_revision':revision,'dataset_sha256':sha(data_path),'dataset_url':f'https://raw.githubusercontent.com/allenai/contrast-sets/{revision}/BoolQ/boolq_perturbed.json','revision':p.REVISION,'checkpoint_hashes':hashes,'expected_parameters':expected,'packages':versions,'cases':cs,'specs':ss}
    admission(); key=a.digest(plan); print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True); phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'approval'); admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); start=time.perf_counter(); rows=[]
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager'); require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'load integrity'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        for s in ss:
            with torch.inference_mode():
                x=torch.tensor([s['ids']],dtype=torch.long,device='cuda:0'); o=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False); require(tuple(o.logits.shape)==(1,1,a.VOCAB),'logit shape'); raw=o.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes(); del o
            torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM cap'); rows.append(score(raw,s)); (OUT/f"view-{s['id']:03d}.f32").write_bytes(raw)
            if len(rows)%4==0: print(f'Completed {len(rows)//4}/24 groups',flush=True)
        after=canary._state(model); require(before==after,'state changed'); save(OUT/'after.json',after); totals=summarize(ss,rows); save(OUT/'summary.json',totals); save(OUT/'status.json',{'status':'complete','calls':len(rows),'seconds':time.perf_counter()-start,'peak_reserved':torch.cuda.max_memory_reserved(0)}); save(OUT/'manifest.json',a.inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor); print(json.dumps(totals,indent=2)); print('STAGE10A COMPLETE'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'completed_views':len(rows)}); raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=['selftest','run','verify']); parser.add_argument('args',nargs='*'); ns=parser.parse_args()
    if ns.mode=='selftest': selftest()
    elif ns.mode=='run': run(Path(ns.args[0]),ns.args[1])
    else: print(json.dumps(verify(Path(ns.args[0]),ns.args[1],ns.args[2]),indent=2))
