"""Independent score reconstruction from recorded read-only evidence."""
import json
import math
from pathlib import Path
from . import design as d, measure as m
from ..comparison import protocol as p
from ..r1.evidence import digest, inventory, read_bound, encode


def load(path):
    b=path.read_bytes(); x=json.loads(b)
    if b!=encode(x): raise ValueError('noncanonical '+str(path))
    return x

def freeze(source,hashes,expected,specs):
    return {'schema':d.SCHEMA,'archive':source,'repository':p.REPO,'revision':p.REVISION,'checkpoint_manifest':p.CHECKPOINT,'checkpoint_hashes':hashes,'expected_parameters':expected,'parent':d.PRIOR,'policy':d.POLICY,'cases':d.panels(),'input_digests':[digest(s) for s in specs]}

def parent_check(root):
    man=read_bound(root/'manifest.json',d.PRIOR['manifest']); plan=read_bound(root/'plan.json',d.PRIOR['plan'])
    if man['status']!='complete' or plan['archive']!=d.PRIOR['source'] or plan['revision']!=p.REVISION or (root/'abort.json').exists(): raise ValueError('parent evidence')
    entries=[x for x in inventory(root)['entries'] if x.get('file')!='manifest.json']
    if entries!=man['entries']: raise ValueError('parent inventory mismatch')
    return plan,load(root/'runtime.json')

def reconstruct(root,plan,tok=None):
    if set(plan['checkpoint_hashes'])!=p.FILES or plan['checkpoint_hashes']['model.safetensors']!=p.WEIGHTS: raise ValueError('checkpoint anchor')
    before=load(root/'before.json'); after=load(root/'after.json'); p.state_check(before,plan['expected_parameters'])
    if before!=after: raise ValueError('state changed')
    env=load(root/'runtime.json')
    if env['revision']!=p.REVISION or env['source']!=plan['archive'] or env['eos']!=[151643,151645] or env['tokenizer_size']!=151665 or env['gpu']!='NVIDIA GeForce RTX 4060 Laptop GPU' or env['deterministic'] is not True or env['seed_torch']!=11 or env['seed_numpy']!=12: raise ValueError('runtime')
    specs=[]; rows=[]
    for c in d.panels():
        folder=root/f'panel-{c["id"]:02d}'; sp=load(folder/'inputs.json'); expected=d.prompt_map(c)
        if set(sp)!=set(expected): raise ValueError('input membership')
        for name,s in sp.items():
            if {k:s[k] for k in expected[name]}!=expected[name] or not 1<=len(s['input_ids'])<=d.MAX_INPUT or any(type(i) is not int or not 0<=i< m.VOCAB for i in s['input_ids']) or len(s['legal_ids'])!=len(s['labels']) or len(set(s['legal_ids']))!=len(s['labels']) or any(type(i) is not int or not 0<=i<m.VOCAB for i in s['legal_ids']): raise ValueError('frozen input')
        if tok is not None and sp!=d.compile_case(tok,c): raise ValueError('tokenization')
        specs.append(sp); records={}
        for name in expected:
            rec=load(folder/f'{name}.json'); vec=folder/f'{name}.f32'
            if vec.exists()!=(name in m.FULL): raise ValueError('vector coverage')
            m.check_record(sp[name],name,rec,vec.read_bytes() if vec.exists() else None,env['eos'],tok); records[name]=rec
        row=m.score(c,sp,records)
        if row!=load(folder/'result.json'): raise ValueError('score mismatch')
        rows.append(row)
    if plan!=freeze(plan['archive'],plan['checkpoint_hashes'],plan['expected_parameters'],specs): raise ValueError('plan drift')
    totals=m.summarize(rows)
    if totals!=load(root/'summary.json') or not 288<=totals['forward_calls']<=d.MAX_CALLS: raise ValueError('summary mismatch')
    return totals

def verify(root,manifest_sha,plan_sha):
    man=read_bound(root/'manifest.json',manifest_sha); plan=read_bound(root/'plan.json',plan_sha)
    entries=[x for x in inventory(root)['entries'] if x.get('file')!='manifest.json']
    if man!={'schema':d.SCHEMA,'status':'complete','entries':entries} or (root/'abort.json').exists(): raise ValueError('manifest or aborted')
    release=load(root/'release.json'); status=load(root/'status.json')
    if release!={'plan_sha':plan_sha,'phrase':d.ACTION+' '+plan_sha,'scope':'read-only reasoning interface'} or status['status']!='complete' or status['cases']!=d.N: raise ValueError('release/status')
    totals=reconstruct(root,plan)
    if status['calls']!=totals['forward_calls'] or sum(x.get('bytes',0) for x in entries)+(root/'manifest.json').stat().st_size>d.MAX_BYTES or status['peak_reserved']>6*1024**3 or not math.isfinite(status['seconds']) or status['seconds']<0: raise ValueError('budget')
    return totals

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('root',type=Path); parser.add_argument('manifest'); parser.add_argument('plan'); a=parser.parse_args()
    print(json.dumps(verify(a.root,a.manifest,a.plan),indent=2))
