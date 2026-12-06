"""Fixed external ablation and exact rollback test. No training, model-proposed
edits, adaptive selection, checkpoint writing, or improvement loop.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
import stage7a as a

need = a.require
DEV = a.DEV
BASE = '7fb38a2f8bbe10166abdc823018b7dba73827cc1'
PARENT = DEV / 'evidence' / 'SELF-EDIT-Stage7A-behavior24-v1'
PPLAN = 'b2ed3fbc3657a3dae8e2d7f3166fc356e15022a7a89bbee72fb06b2212083648'
PMAN = 'a688b7c4f6ae5e9520297638fd3875a11d0093775223db4006ac9e8181ba9834'
PSOURCE = '55e94072d639d1b53910cfdbc7b6b0b4eb79b4de4f2658b1c0da58d33815dcdd'
ACTION = 'APPROVE FIXED-ABLATION288'
TARGET = 'model.layers.21.mlp.down_proj.weight'
KEY = 'parameter/' + TARGET
SHAPE = [1536, 8960]
CONDS = ('original', 'ablated', 'restored')
POLICY = {'purpose': 'externally imposed whole-tensor ablation and exact rollback; development-only',
          'target': TARGET, 'shape': SHAPE, 'operation': 'replace tensor with all zeros temporarily',
          'conditions': list(CONDS), 'views_per_condition': 96, 'maximum_calls': 288,
          'selection': 'one externally specified tensor, no search or retry',
          'training': False, 'model_proposed_edits': False, 'persistent_checkpoint_changes': False,
          'primary_endpoint': 'paired correctness losses and gains by task and category',
          'rollback_endpoint': 'exact original registered state and full-logit parity'}


def parent_check(parent):
    need(a.sha(REPO / 'stage7a.py') == PSOURCE, 'Stage 7A source mismatch')
    summary = a.verify(parent, PPLAN, PMAN)
    plan = a.load(parent / 'plan.json')
    need(summary['overall']['correct_views'] == 95, 'Historical result mismatch')
    need(plan['expected_parameters'][KEY]['shape'] == SHAPE, 'Target shape mismatch')
    return plan


def freeze(parent):
    return {'schema': 'selfedit.stage17a.fixed-ablation.v1', 'base': BASE,
            'source_sha': a.sha(Path(__file__)), 'parent_plan': PPLAN,
            'parent_manifest': PMAN, 'policy': POLICY, 'revision': parent['revision'],
            'checkpoint_hashes': parent['checkpoint_hashes'],
            'expected_parameters': parent['expected_parameters'], 'packages': parent['packages'],
            'cases': parent['cases'], 'specs': parent['specs']}


def filename(i, cond):
    return f'view-{i:03d}-{cond}.f32'


def summarize(plan, rows):
    need(set(rows) == {(i, c) for i in range(96) for c in CONDS}, 'Scoring coverage')
    def group(ids):
        views = [4*j+k for j in ids for k in range(4)]
        before = [rows[i, 'original']['correct'] for i in views]
        ablated = [rows[i, 'ablated']['correct'] for i in views]
        restored = [rows[i, 'restored']['correct'] for i in views]
        return {'tasks': len(ids), 'views': len(views),
                'correct': {c: sum(rows[i,c]['correct'] for i in views) for c in CONDS},
                'fully_correct_tasks': {c: sum(all(rows[4*j+k,c]['correct'] for k in range(4)) for j in ids) for c in CONDS},
                'ties': {c: sum(rows[i,c]['tie'] for i in views) for c in CONDS},
                'original_correct_to_ablated_wrong': sum(x and not y for x,y in zip(before,ablated)),
                'original_wrong_to_ablated_correct': sum(not x and y for x,y in zip(before,ablated)),
                'ablated_wrong_to_restored_correct': sum(not x and y for x,y in zip(ablated,restored)),
                'ablated_correct_to_restored_wrong': sum(x and not y for x,y in zip(ablated,restored)),
                'changed_ablation_predictions': sum(rows[i,'original']['selected'] != rows[i,'ablated']['selected'] for i in views)}
    return {'overall': group(list(range(24))),
            'categories': {g: group([c['id'] for c in plan['cases'] if c['group']==g]) for g in a.DATA},
            'per_task': [{'id': j, 'category': plan['cases'][j]['group'],
                          'correct': {c: sum(rows[4*j+k,c]['correct'] for k in range(4)) for c in CONDS}} for j in range(24)],
            'interpretation': 'Artificial lesion only. No claim of a natural fault, self-diagnosis, self-repair, or improvement.'}


def state_check(before, during, after, plan):
    params = {k: {'shape':v['shape'], 'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    need(params == plan['expected_parameters'] and len(params)==339, 'Original parameter bytes or names mismatch')
    need(set(before)-set(params)=={'buffer/model.rotary_emb.inv_freq'}, 'Buffer registry mismatch')
    need(set(before)==set(during)==set(after), 'Registry keys changed')
    need(before == after, 'Exact rollback state mismatch')
    zero_hash = hashlib.sha256(bytes(2*SHAPE[0]*SHAPE[1])).hexdigest()
    need(before[KEY]['sha256'] != zero_hash, 'Original tensor already zero')
    want = dict(before)
    want[KEY] = dict(before[KEY], sha256=zero_hash)
    need(during == want, 'Unexpected change to target or unrelated state')


@contextlib.contextmanager
def fixed_ablation(tensor):
    import torch
    backup = tensor.detach().cpu().clone()
    try:
        with torch.no_grad():
            tensor.zero_()
        yield
    finally:
        with torch.no_grad():
            tensor.copy_(backup)
        if tensor.is_cuda:
            torch.cuda.synchronize(tensor.device)
        need(torch.equal(tensor.detach().cpu(), backup), 'Backup restoration failed')


def verify(out, ph, mh, parent=PARENT):
    plan = freeze(parent_check(parent))
    need(a.sha(out/'plan.json')==ph and a.load(out/'plan.json')==plan, 'Plan mismatch')
    need(a.load(out/'release.json')=={'plan_sha':ph,'phrase':ACTION+' '+ph}, 'Approval mismatch')
    need(not (out/'abort.json').exists(), 'Aborted run')
    need(a.sha(out/'manifest.json')==mh and a.load(out/'manifest.json')==a.inventory(out), 'Manifest mismatch')
    state_check(a.load(out/'before.json'), a.load(out/'during.json'), a.load(out/'after.json'), plan)
    rows = {}
    for i,sp in enumerate(plan['specs']):
        old = (parent/f'view-{i:03d}.f32').read_bytes()
        for c in CONDS:
            raw = (out/filename(i,c)).read_bytes()
            if c in ('original','restored'):
                need(raw==old, f'Historical or rollback logit mismatch: {i} {c}')
            rows[i,c] = a.score(raw,sp)
    report = summarize(plan,rows)
    need(report==a.load(out/'summary.json'), 'Summary replay mismatch')
    status = a.load(out/'status.json')
    need(status['status']=='complete' and status['calls']==288 and 0<status['peak_reserved']<=6*2**30, 'Incomplete run or memory bound')
    expected = {'plan.json','release.json','before.json','during.json','after.json','summary.json','status.json'} | {filename(i,c) for i in range(96) for c in CONDS}
    need(set(a.inventory(out))==expected,'Unexpected evidence inventory')
    return report


def selftest(parent=PARENT):
    import torch
    plan = parent_check(parent)
    a.selftest()
    # Test exact rollback on a small disposable tensor, including an exception.
    t = torch.nn.Parameter(torch.arange(12,dtype=torch.bfloat16).reshape(3,4),requires_grad=False)
    original = t.detach().clone()
    with fixed_ablation(t):
        need(torch.count_nonzero(t).item()==0,'Toy ablation')
    need(torch.equal(t,original),'Toy rollback')
    try:
        with fixed_ablation(t):
            raise RuntimeError('intentional test exception')
    except RuntimeError as e:
        need(str(e)=='intentional test exception','Unexpected exception')
    need(torch.equal(t,original),'Exception rollback')
    # Verify paired summary against the actual archived predictions and a synthetic all-tie condition.
    import numpy as np
    rows={}
    zero=np.zeros(a.VOCAB,dtype='<f4').tobytes()
    for i,sp in enumerate(plan['specs']):
        original_score=a.score((parent/f'view-{i:03d}.f32').read_bytes(),sp)
        rows[i,'original']=original_score
        rows[i,'restored']=original_score
        rows[i,'ablated']=a.score(zero,sp)
    r=summarize(plan,rows)['overall']
    need(r['correct']=={'original':95,'ablated':0,'restored':95} and r['original_correct_to_ablated_wrong']==95 and r['ablated_wrong_to_restored_correct']==95,'Paired score control')
    before = a.load(parent/'before.json')
    during = dict(before)
    during[KEY] = dict(before[KEY],sha256=hashlib.sha256(bytes(2*SHAPE[0]*SHAPE[1])).hexdigest())
    state_check(before,during,before,plan)
    bad=dict(during); bad['buffer/model.rotary_emb.inv_freq']=dict(bad['buffer/model.rotary_emb.inv_freq'],sha256='0'*64)
    try:
        state_check(before,bad,before,plan)
    except ValueError:
        pass
    else:
        raise ValueError('Unrelated-state corruption not rejected')
    print('[PASS] Historical replay, synthetic paired scoring, exact toy rollback, exception cleanup and unrelated-state rejection',flush=True)


def run(folder):
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    import numpy as np, torch, psutil
    from transformers import AutoTokenizer, AutoModelForCausalLM
    out=folder/'evidence'
    need(not out.exists(),'Previous evidence exists; preserve')
    need(subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==BASE,'Protected commit mismatch')
    need(not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip(),'Working tree not clean')
    parent=parent_check(PARENT)
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    need(hashes==parent['checkpoint_hashes'] and expected==parent['expected_parameters'] and settings()==parent['packages'],'Checkpoint/environment mismatch')
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    need(a.compile_specs(tok,parent['cases'])==parent['specs'],'Tokenizer mismatch')
    plan=freeze(parent)
    def admission():
        need(torch.cuda.is_available(),'CUDA unavailable')
        torch.cuda.set_device(0)
        need(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30
        free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True)
        need(ram>=3.5 and free>=5,'Insufficient headroom')
    admission()
    ph=a.digest(plan)
    print(ACTION+' '+ph,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip()
    need(phrase==ACTION+' '+ph,'Exact approval required before model load')
    admission()
    out.mkdir(); a.save(out/'plan.json',plan); a.save(out/'release.json',{'plan_sha':ph,'phrase':phrase})
    started=time.perf_counter(); rows={}; calls=0
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11)
        torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        need(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),'Load integrity')
        need(all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'Architecture mismatch')
        model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); a.save(out/'before.json',before)
        target=dict(model.named_parameters(remove_duplicate=False))[TARGET]
        need(list(target.shape)==SHAPE and target.dtype==torch.bfloat16,'Fixed tensor mismatch')
        def evaluate(cond):
            nonlocal calls
            for i,sp in enumerate(plan['specs']):
                with torch.inference_mode():
                    x=torch.tensor([sp['ids']],dtype=torch.long,device='cuda:0')
                    output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                    need(tuple(output.logits.shape)==(1,1,a.VOCAB),'Logit shape')
                    raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes()
                calls+=1
                torch.cuda.synchronize(0); need(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM bound')
                if cond in ('original','restored'):
                    need(raw==(PARENT/f'view-{i:03d}.f32').read_bytes(),f'Logit parity mismatch: {cond} {i}')
                rows[i,cond]=a.score(raw,sp)
                with (out/filename(i,cond)).open('xb') as f: f.write(raw)
                if (i+1)%24==0: print(f'{cond}: {i+1}/96 views',flush=True)
        evaluate('original')
        need(canary._state(model)==before,'Original evaluation changed state')
        with fixed_ablation(target):
            during=canary._state(model)
            state_check(before,during,before,plan)
            a.save(out/'during.json',during)
            evaluate('ablated')
            need(canary._state(model)==during,'Ablated evaluation changed state')
        after=canary._state(model); state_check(before,during,after,plan)
        evaluate('restored')
        need(canary._state(model)==after,'Restored evaluation changed state')
        a.save(out/'after.json',after)
        report=summarize(plan,rows); a.save(out/'summary.json',report)
        a.save(out/'status.json',{'status':'complete','calls':calls,'seconds':time.perf_counter()-started,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        a.save(out/'manifest.json',a.inventory(out)); mh=a.sha(out/'manifest.json')
        verify(out,ph,mh)
        print(json.dumps(report,indent=2)); print('[PASS] Saved-vector replay and exact rollback'); print('Plan SHA-256:',ph); print('Manifest SHA-256:',mh)
    except BaseException as e:
        a.save(out/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'completed_calls':calls})
        raise


if __name__=='__main__':
    mode=sys.argv[2]
    if mode=='selftest': selftest(Path(sys.argv[3]) if len(sys.argv)>3 else PARENT)
    elif mode=='run': run(Path(sys.argv[3]))
    elif mode=='verify': print(json.dumps(verify(Path(sys.argv[3]),sys.argv[4],sys.argv[5]),indent=2))
    else: raise ValueError('Unknown mode')
