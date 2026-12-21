"""One-time independent evaluation of the existing Stage17A fixed intervention
on the already recorded Stage10A development contrast set. No adaptive editing,
model-proposed changes, checkpoint saving, training, or optimization loop.
"""
import hashlib, json, os, random, subprocess, sys, time, zipfile
from pathlib import Path
import importlib.util
import numpy as np

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
import stage7a as a
import stage10a as b
DEV = a.DEV
BASE = '7fb38a2f8bbe10166abdc823018b7dba73827cc1'
HASHES = {
    'stage7a.py':'55e94072d639d1b53910cfdbc7b6b0b4eb79b4de4f2658b1c0da58d33815dcdd',
    'stage10a.py':'ad1552ff13e091d7904755ac0cf93c3595567b969fe8090fd10a97c21ea07a57',
    'stage17a.py':'62cd7131946281b1e488d089bb0231ea4b55385d15884e35647f7c0b19b9f4f8',
}
ANCHORS = {
 '10A': ('d5658733bbe1515010025df80c200aab175a2439c11a6d2a8f7145ff079776ad','598868ba663c74e0fea2cbaf5f2341572f8ee33f813a2ba622464cd18ce141a4','9ab53730af5decda394b4e71d11f7528ef90c21845ad825726e3889f86d25979'),
 '17A': ('8ddc1028d5cdd80f0082ca57696da04397e6acb00f9a7e7c89a00479569a4f40','ed068ded6c580cd77c5ddb9dc895b8befe44b2db451b5cb71c97fc5ee1a9f361','b6b48565149421646a4be3443419279555a2b9bf2620b535b7a0df0cdc763022'),
}
CONDS = ('original','ablated','restored')
ACTION = 'APPROVE FIXED-REPLICATION288'
need = a.require

def sha(raw): return hashlib.sha256(raw).hexdigest()

def j(z, n): return json.loads(z.read(n))

def load_old(path):
    for name in ('stage7a.py','stage10a.py'):
        need(a.sha(REPO/name)==HASHES[name],name+' mismatch')
    need(a.sha(path)==HASHES['stage17a.py'],'Stage17A source mismatch')
    s=importlib.util.spec_from_file_location('stage17a_frozen',path)
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m

def verify_archive(path, label):
    h,ph,mh=ANCHORS[label]
    need(a.sha(path)==h,label+' archive mismatch')
    with zipfile.ZipFile(path) as z:
        need(sha(z.read('plan.json'))==ph and sha(z.read('manifest.json'))==mh,label+' anchor mismatch')
        manifest=j(z,'manifest.json'); names=z.namelist()
        need(len(names)==len(set(names)) and set(names)==set(manifest)|{'manifest.json'},'inventory mismatch')
        for n,v in manifest.items(): need(sha(z.read(n))==v,'member mismatch '+n)
        return j(z,'plan.json')

def parents(z10,z17,old):
    p10=verify_archive(z10,'10A'); p17=verify_archive(z17,'17A')
    need(p10['checkpoint_hashes']==p17['checkpoint_hashes'] and p10['expected_parameters']==p17['expected_parameters'] and p10['packages']==p17['packages'],'checkpoint mismatch')
    need(p17['source_sha']==HASHES['stage17a.py'] and p17['policy']==old.POLICY,'intervention mismatch')
    need(p10['source_sha']==HASHES['stage10a.py'] and len(p10['specs'])==96 and len(p10['cases'])==24,'scope mismatch')
    with zipfile.ZipFile(z17) as z:
        old.state_check(j(z,'before.json'),j(z,'during.json'),j(z,'after.json'),p17)
        need(j(z,'summary.json')['overall']['correct']==dict.fromkeys(CONDS,95),'Stage17A summary mismatch')
    with zipfile.ZipFile(z10) as z:
        need(j(z,'before.json')==j(z,'after.json'),'Stage10A state mismatch')
        actual={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in j(z,'before.json').items() if k.startswith('parameter/')}
        need(actual==p10['expected_parameters'],'baseline checkpoint mismatch')
        rows=[b.score(z.read(f'view-{i:03d}.f32'),sp) for i,sp in enumerate(p10['specs'])]
        need(b.summarize(p10['specs'],rows)==j(z,'summary.json') and sum(r['correct'] for r in rows)==70,'historical scoring mismatch')
    return p10

def plan_for(p):
    return {'schema':'selfedit.stage18b.fixed-replication.v1','base':BASE,'source_sha':a.sha(Path(__file__)),'parent_anchors':{k:list(v) for k,v in ANCHORS.items()},'source_hashes':HASHES,'checkpoint_hashes':p['checkpoint_hashes'],'expected_parameters':p['expected_parameters'],'packages':p['packages'],'revision':p['revision'],'cases':p['cases'],'specs':p['specs'],'policy':{'scope':'existing Stage17A intervention only, existing Stage10A development prompts','calls':288,'conditions':list(CONDS),'primary':'paired correctness transitions; descriptive, no success threshold','no_adaptive_selection':True,'no_model_proposals':True,'no_persistent_changes':True,'no_training':True}}

def filename(i,c): return f'view-{i:03d}-{c}.f32'

def summary(plan,rows):
    need(set(rows)=={(i,c) for i in range(96) for c in CONDS},'coverage')
    def group(ids):
        x=[rows[i,'original']['correct'] for i in ids]; y=[rows[i,'ablated']['correct'] for i in ids]
        return {'views':len(ids),'correct':{c:sum(rows[i,c]['correct'] for i in ids) for c in CONDS},'correct_to_wrong':sum(u and not v for u,v in zip(x,y)),'wrong_to_correct':sum(not u and v for u,v in zip(x,y)),'changed_predictions':sum(rows[i,'original']['selected']!=rows[i,'ablated']['selected'] for i in ids)}
    return {'overall':group(list(range(96))), 'by_variant':{str(v):group([i for i,s in enumerate(plan['specs']) if s['variant']==v]) for v in (0,1)},'fully_correct_groups':{c:sum(all(rows[i,c]['correct'] for i in range(4*g,4*g+4)) for g in range(24)) for c in CONDS},'ties':{c:sum(rows[i,c]['tie'] for i in range(96)) for c in CONDS},'interpretation':'Retrospective development-set replication of one artificial intervention; not evidence of natural faults, self-repair, or RSI.'}

def selftest(z10,z17,old):
    p=parents(z10,z17,old); plan=plan_for(p); rows={}
    zero=np.zeros(a.VOCAB,dtype='<f4').tobytes()
    with zipfile.ZipFile(z10) as z:
        for i,s in enumerate(p['specs']):
            r=b.score(z.read(f'view-{i:03d}.f32'),s)
            rows[i,'original']=rows[i,'restored']=r
            rows[i,'ablated']=b.score(zero,s)
    r=summary(plan,rows)
    need(r['overall']['correct']=={'original':70,'ablated':0,'restored':70} and r['overall']['correct_to_wrong']==70 and r['ties']['ablated']==96,'synthetic control failed')
    print('[PASS] Both archive manifests, historical scoring, fixed-state records and all-tie scoring control',flush=True)
    return p

def verify(out,ph,mh,z10,z17,old):
    plan=plan_for(parents(z10,z17,old))
    need(a.sha(out/'plan.json')==ph and a.load(out/'plan.json')==plan,'plan mismatch')
    need(a.load(out/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph},'approval mismatch')
    need(not (out/'abort.json').exists() and a.sha(out/'manifest.json')==mh and a.load(out/'manifest.json')==a.inventory(out),'manifest mismatch')
    old.state_check(a.load(out/'before.json'),a.load(out/'during.json'),a.load(out/'after.json'),plan)
    rows={}
    with zipfile.ZipFile(z10) as z:
        for i,s in enumerate(plan['specs']):
            historical=z.read(f'view-{i:03d}.f32')
            for c in CONDS:
                raw=(out/filename(i,c)).read_bytes()
                if c!='ablated': need(raw==historical,'baseline/rollback parity mismatch')
                rows[i,c]=b.score(raw,s)
    report=summary(plan,rows); need(report==a.load(out/'summary.json'),'summary mismatch')
    status=a.load(out/'status.json'); need(status['status']=='complete' and status['calls']==288 and 0<status['peak_reserved']<=6*2**30,'status mismatch')
    need(set(a.inventory(out))=={'plan.json','release.json','before.json','during.json','after.json','summary.json','status.json'}|{filename(i,c) for i in range(96) for c in CONDS},'output inventory')
    return report

def run(folder,z10,z17,old):
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    import torch,psutil
    from transformers import AutoTokenizer,AutoModelForCausalLM
    need(subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==BASE,'protected commit mismatch')
    need(not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip(),'working tree not clean')
    prev=selftest(z10,z17,old); plan=plan_for(prev); out=folder/'evidence'; need(not out.exists(),'preserve prior evidence')
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    need(hashes==plan['checkpoint_hashes'] and expected==plan['expected_parameters'] and settings()==plan['packages'],'checkpoint/environment mismatch')
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    rebuilt=[]
    for g,c in enumerate(plan['cases']):
        specs=b.specs_for(c,tok); need(specs is not None and len(specs)==4,'tokenizer admission')
        rebuilt.extend(dict(s,group=g,id=4*g+k) for k,s in enumerate(specs))
    need(rebuilt==plan['specs'],'tokenizer parity mismatch')
    def admission():
        need(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        need(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); need(ram>=3.5 and free>=5,'insufficient memory')
    admission(); ph=a.digest(plan); print(ACTION+' '+ph,flush=True); phrase=input('Paste ENTIRE approval line > ').strip(); need(phrase==ACTION+' '+ph,'approval mismatch'); admission()
    out.mkdir(); a.save(out/'plan.json',plan); a.save(out/'release.json',{'plan_sha':ph,'phrase':phrase}); started=time.perf_counter(); rows={}; calls=0
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        need(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')) and all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'load integrity'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); a.save(out/'before.json',before)
        target=dict(model.named_parameters(remove_duplicate=False))[old.TARGET]; need(list(target.shape)==old.SHAPE and target.dtype==torch.bfloat16,'fixed intervention mismatch')
        with zipfile.ZipFile(z10) as historical:
            def evaluate(c):
                nonlocal calls
                for i,s in enumerate(plan['specs']):
                    with torch.inference_mode():
                        x=torch.tensor([s['ids']],dtype=torch.long,device='cuda:0'); o=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False); need(tuple(o.logits.shape)==(1,1,a.VOCAB),'logit shape'); raw=o.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes(); del o
                    calls+=1; torch.cuda.synchronize(0); need(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM cap')
                    if c!='ablated': need(raw==historical.read(f'view-{i:03d}.f32'),f'historical/rollback parity {c} {i}')
                    rows[i,c]=b.score(raw,s); (out/filename(i,c)).write_bytes(raw)
                    if (i+1)%24==0: print(f'{c}: {i+1}/96',flush=True)
            evaluate('original'); need(canary._state(model)==before,'baseline state change')
            # Reuse only the exact already executed Stage17A transaction; no new edit rule.
            with old.fixed_ablation(target):
                during=canary._state(model); old.state_check(before,during,before,plan); a.save(out/'during.json',during); evaluate('ablated'); need(canary._state(model)==during,'unexpected state change')
            after=canary._state(model); old.state_check(before,during,after,plan); evaluate('restored'); need(canary._state(model)==after,'restored state changed'); a.save(out/'after.json',after)
        report=summary(plan,rows); a.save(out/'summary.json',report); a.save(out/'status.json',{'status':'complete','calls':calls,'peak_reserved':torch.cuda.max_memory_reserved(0),'seconds':time.perf_counter()-started}); a.save(out/'manifest.json',a.inventory(out)); mh=a.sha(out/'manifest.json'); verify(out,ph,mh,z10,z17,old); print(json.dumps(report,indent=2)); print('[PASS] replay and rollback')
    except BaseException as e:
        a.save(out/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'completed_calls':calls}); raise

if __name__=='__main__':
    mode=sys.argv[2]; z10,z17,source=map(Path,sys.argv[3:6]); old=load_old(source)
    if mode=='selftest': selftest(z10,z17,old)
    elif mode=='run': run(Path(sys.argv[6]),z10,z17,old)
    elif mode=='verify': print(json.dumps(verify(Path(sys.argv[6]),sys.argv[7],sys.argv[8],z10,z17,old),indent=2))
    else: raise ValueError('unknown mode')
