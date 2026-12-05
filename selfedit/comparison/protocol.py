"""Frozen Stage 6A comparison, checkpoint admission and offline reconstruction."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from ..diagnostic import design as d, measure as m, review as a
from ..r1.evidence import digest, inventory, read_bound

REVISION='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
REPO='Qwen/Qwen2.5-1.5B-Instruct'
WEIGHTS='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
CHECKPOINT='069033c9e417ecb0c176bfaf4881531f313b13b237097e5dc40bff7599d6f8d1'
A_SOURCE='16bf415efc071ace1aaf6b33ab1c8f1d433e63af52b43130bf61850ba429a847'
A_PLAN='5e743f83ec5c27ac96991242b918bf0b2cab4f721ef6ec8b8d4fd5ac803bbc40'
A_MANIFEST='af03805670f45f4c36b7d8e4a29194d428b231b444f632208865e9a617409386'
ACTION='APPROVE MATCHED48'
SCHEMA='selfedit.matched48.v1'
FILES={'config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'}
CONFIG={'model_type':'qwen2','num_hidden_layers':28,'hidden_size':1536,'intermediate_size':8960,'num_attention_heads':12,'num_key_value_heads':2,'vocab_size':151936}

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def checkpoint(snapshot, manifest):
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CHECKPOINT: raise ValueError('checkpoint acquisition manifest mismatch')
    rec=json.loads(raw)
    if rec['repository']!=REPO or rec['revision']!=REVISION or rec['license']!='apache-2.0' or set(rec['hashes'])!=FILES or rec['hashes']['model.safetensors']!=WEIGHTS: raise ValueError('checkpoint identity')
    if any(rec[k] is not False for k in ('model_loaded','inference_performed','weights_modified')): raise ValueError('acquisition record')
    for n,h in rec['hashes'].items():
        if sha(snapshot/n)!=h: raise ValueError('checkpoint file mismatch: '+n)
    cfg=json.loads((snapshot/'config.json').read_bytes())
    if cfg!=rec['config'] or any(cfg.get(k)!=v for k,v in CONFIG.items()): raise ValueError('architecture mismatch')
    return rec['hashes'], tensor_catalog(snapshot/'model.safetensors',cfg.get('tie_word_embeddings',False))

def tensor_catalog(path,tied):
    """Compute raw BF16 tensor hashes from the local safetensors file, without loading a model."""
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 2<=n<=16_000_000: raise ValueError('header size')
        header=json.loads(f.read(n)); header.pop('__metadata__',None)
        end=path.stat().st_size-8-n; result={}; cursor=0
        for name,h in sorted(header.items(),key=lambda kv:kv[1]['data_offsets'][0]):
            lo,hi=h['data_offsets']; shape=h['shape']
            if h['dtype']!='BF16' or lo!=cursor or hi<=lo or hi>end or hi-lo!=2*math.prod(shape): raise ValueError('tensor layout: '+name)
            f.seek(8+n+lo); remaining=hi-lo; hasher=hashlib.sha256()
            while remaining:
                block=f.read(min(remaining,4*1024*1024))
                if not block: raise ValueError('truncated tensor')
                hasher.update(block); remaining-=len(block)
            result['parameter/'+name]={'shape':shape,'sha256':hasher.hexdigest()}; cursor=hi
        if cursor!=end: raise ValueError('unaccounted checkpoint bytes')
    if tied:
        embed=result['parameter/model.embed_tokens.weight']; head='parameter/lm_head.weight'
        if head in result and result[head]!=embed: raise ValueError('inconsistent tied checkpoint')
        result[head]=embed
    return result

def state_check(state,expected):
    params={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in state.items() if k.startswith('parameter/')}
    if params!=expected: raise ValueError('loaded parameter bytes or names differ from checkpoint')
    if set(state)-set(params)!={'buffer/model.rotary_emb.inv_freq'}: raise ValueError('unexpected buffers')
    if any(state[k]['dtype']!='torch.bfloat16' or state[k]['device']!='cuda:0' for k in params): raise ValueError('parameter device/dtype')

def prior(root):
    totals=a.verify(root,A_MANIFEST,A_PLAN)
    plan=read_bound(root/'plan.json',A_PLAN)
    if plan!=d.freeze(A_SOURCE): raise ValueError('parent plan mismatch')
    specs=[a.load(root/f'panel-{c["id"]:02d}'/'inputs.json') for c in plan['cases']]
    rows=[a.load(root/f'panel-{c["id"]:02d}'/'result.json') for c in plan['cases']]
    return plan,specs,rows,totals,a.load(root/'runtime.json')

def freeze(source,hashes,expected,specs):
    return {'schema':SCHEMA,'archive':source,'repository':REPO,'revision':REVISION,'checkpoint_manifest':CHECKPOINT,'checkpoint_hashes':hashes,'expected_parameters':expected,'parent_plan':A_PLAN,'parent_manifest':A_MANIFEST,'parent_source':A_SOURCE,'policy':d.POLICY,'cases':d.panels(),'input_digests':[digest(s) for s in specs]}

def compare(old,new):
    if [x['id'] for x in old]!=list(range(48)) or [x['id'] for x in new]!=list(range(48)): raise ValueError('paired row coverage')
    result={}
    for v in d.VIEWS:
        counts=dict.fromkeys(('00','01','10','11'),0)
        for x,y in zip(old,new,strict=True): counts[f'{int(x["scores"][v]["hit"])}{int(y["scores"][v]["hit"])}']+=1
        result[v]={'small_hits':counts['10']+counts['11'],'large_hits':counts['01']+counts['11'],'paired':counts,'delta_hits':counts['01']-counts['10']}
    return result

def reconstruct(root,plan,parent,tok=None):
    _,specs,old,old_summary,old_env=parent
    if plan!=freeze(plan['archive'],plan['checkpoint_hashes'],plan['expected_parameters'],specs): raise ValueError('plan drift')
    if set(plan['checkpoint_hashes'])!=FILES or plan['checkpoint_hashes']['model.safetensors']!=WEIGHTS: raise ValueError('weight anchor')
    before=a.load(root/'before.json'); after=a.load(root/'after.json'); state_check(before,plan['expected_parameters'])
    if before!=after: raise ValueError('state changed')
    env=a.load(root/'runtime.json')
    if env['revision']!=REVISION or env['source']!=plan['archive'] or env['eos']!=old_env['eos'] or env['packages']!=old_env['packages'] or env['gpu']!=old_env['gpu'] or env['tokenizer_size']!=old_env['tokenizer_size'] or not env['deterministic'] or env['seed_torch']!=11 or env['seed_numpy']!=12: raise ValueError('runtime mismatch')
    rows=[]
    for c,sp in zip(plan['cases'],specs,strict=True):
        folder=root/f'panel-{c["id"]:02d}'
        if a.load(folder/'inputs.json')!=sp or (tok is not None and m.compile_case(tok,c)!=sp): raise ValueError('matched input mismatch')
        scores={}; calls=tokens=0
        for v in d.VIEWS:
            rec=a.load(folder/f'{v}.json'); vec=folder/f'{v}.f32'
            if vec.exists()!=(v in d.POLICY['full_first_vectors']): raise ValueError('vector coverage')
            m.validate_record(sp[v],v,rec,vec.read_bytes() if vec.exists() else None,env['eos'],tok)
            scores[v]=m.score(c,v,rec); calls+=len(rec['steps']); tokens+=sum(s['length'] for s in rec['steps'])
        row={'id':c['id'],'group':c['group'],'scores':scores,'calls':calls,'tokens':tokens}
        if row!=a.load(folder/'result.json'): raise ValueError('score mismatch')
        rows.append(row)
    totals=m.summary(rows); totals['stage']='6B-development-only'; totals['comparison']=compare(old,rows)
    if totals!=a.load(root/'summary.json') or not 288<=totals['forward_calls']<=432: raise ValueError('summary mismatch')
    return totals

def verify(root,manifest_sha,plan_sha,parent_root):
    manifest=read_bound(root/'manifest.json',manifest_sha)
    entries=[x for x in inventory(root)['entries'] if x.get('file')!='manifest.json']
    if manifest!={'schema':SCHEMA,'status':'complete','entries':entries} or (root/'abort.json').exists(): raise ValueError('manifest mismatch or aborted')
    plan=read_bound(root/'plan.json',plan_sha); release=a.load(root/'release.json'); status=a.load(root/'status.json')
    if release!={'plan_sha':plan_sha,'phrase':ACTION+' '+plan_sha,'scope':'read-only matched development'} or status['status']!='complete' or status['cases']!=48: raise ValueError('release/status')
    totals=reconstruct(root,plan,prior(parent_root))
    if status['calls']!=totals['forward_calls'] or sum(x.get('bytes',0) for x in entries)+(root/'manifest.json').stat().st_size>d.POLICY['max_bytes'] or status['peak_reserved']>6*1024**3: raise ValueError('budget')
    return totals

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('manifest'); p.add_argument('plan'); p.add_argument('parent',type=Path); x=p.parse_args()
    print(json.dumps(verify(x.root,x.manifest,x.plan,x.parent),indent=2))
