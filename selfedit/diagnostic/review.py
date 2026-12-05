"""Offline evidence review. No checkpoint, model, or GPU needed for public replay."""
import argparse
import json
from pathlib import Path
from ..r1.evidence import read_bound, inventory, digest
from ..development.design import ANCHORS
from . import design as d, measure as m


def load(path):
    raw=path.read_bytes(); obj=json.loads(raw)
    from ..r1.evidence import encode
    if raw!=encode(obj): raise ValueError('noncanonical '+str(path))
    return obj


def reconstruct(root, plan, tok=None):
    if plan!=d.freeze(plan['archive']): raise ValueError('plan mismatch')
    baseline,after=load(root/'before.json'),load(root/'after.json')
    if baseline!=after or len(baseline)!=292 or digest({k:v['sha256'] for k,v in baseline.items()})!=ANCHORS['registered']:
        raise ValueError('model state mismatch')
    env=load(root/'runtime.json'); eos=env['eos']
    rows=[]
    for c in plan['cases']:
        folder=root/f"panel-{c['id']:02d}"; specs=load(folder/'inputs.json')
        if set(specs)!=set(d.VIEWS): raise ValueError('input coverage')
        if tok is not None and specs!=m.compile_case(tok,c): raise ValueError('tokenizer reconstruction')
        scores={}; calls=tokens=0
        for view in d.VIEWS:
            spec=specs[view]
            if d.render(c,view) not in spec['text']: raise ValueError('prompt mismatch')
            rec=load(folder/f'{view}.json'); vector=folder/f'{view}.f32'
            if vector.exists() != (view in d.POLICY['full_first_vectors']): raise ValueError('vector coverage')
            m.validate_record(spec,view,rec,vector.read_bytes() if vector.exists() else None,eos,tok)
            scores[view]=m.score(c,view,rec); calls+=len(rec['steps']); tokens+=sum(s['length'] for s in rec['steps'])
        row={'id':c['id'],'group':c['group'],'scores':scores,'calls':calls,'tokens':tokens}
        if row!=load(folder/'result.json'): raise ValueError('score mismatch')
        rows.append(row)
    totals=m.summary(rows)
    if totals!=load(root/'summary.json') or not 288<=totals['forward_calls']<=432: raise ValueError('summary mismatch')
    return totals


def verify(root,manifest_sha,plan_sha):
    manifest=read_bound(root/'manifest.json',manifest_sha)
    entries=[x for x in inventory(root)['entries'] if x.get('file')!='manifest.json']
    if manifest!={'schema':'selfedit.readonly48.v1','status':'complete','entries':entries}: raise ValueError('manifest mismatch')
    plan=read_bound(root/'plan.json',plan_sha)
    release=load(root/'release.json'); status=load(root/'status.json')
    if release['plan_sha']!=plan_sha or release['phrase']!=d.ACTION+' '+plan_sha or status['status']!='complete' or status['cases']!=48: raise ValueError('release/status')
    result=reconstruct(root,plan)
    if status['calls']!=result['forward_calls'] or sum(x.get('bytes',0) for x in entries)+(root/'manifest.json').stat().st_size>d.POLICY['max_bytes']: raise ValueError('budget')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('manifest'); p.add_argument('plan'); a=p.parse_args()
    print(json.dumps(verify(a.root,a.manifest,a.plan),indent=2))
