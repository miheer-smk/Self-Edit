"""Read-only measurements and independently reconstructible descriptive scores."""
from collections import Counter
import math
import numpy as np
from ..r1.records import measure_choices
from ..development.instrument import prompt_ids, first_step, decode_reply
from ..development.design import LABELS, VOCAB
from . import design as d


def compile_case(tok,c): return {v:prompt_ids(tok,d.render(c,v),True) for v in d.VIEWS}


def observe(engine,spec,view):
    ids=spec['input_ids']; x,meta=engine.forward(ids)
    first=first_step(x,spec['legal_ids']); steps=[meta]; gen=None
    if view=='raw':
        tokens=[meta['top']]
        while tokens[-1] not in engine.eos and tokens[-1]<len(engine.tok) and len(tokens)<4:
            _,step=engine.forward(ids+tokens); steps.append(step); tokens.append(step['top'])
        gen=decode_reply(engine.tok,tokens,engine.eos)
    return {'first':first,'steps':steps,'generation':gen},x.tobytes()


def score(c,view,rec):
    x=rec['first']; scores=tuple(x['legal_logits']); gen=rec['generation']
    if (view=='raw') != (gen is not None): raise ValueError('free coverage')
    q=measure_choices(LABELS,scores,None if gen is None else gen['text'])
    if gen is not None and gen['stop']!='eos': q.update(free=None,free_status='invalid')
    lab=d.labels(c,view); gold=lab[c['target_row']]
    return {**q,'hit':q['constrained']==gold,'row':lab.index(q['constrained']),
            'tie':scores.count(max(scores))>1,'free_hit':None if gen is None else q['free']==gold,
            'controls':{k:v==gold for k,v in d.controls(c,view).items()}}


def summary(rows):
    if [r['id'] for r in rows]!=list(range(d.N)): raise ValueError('incomplete cases')
    out={}
    for v in d.VIEWS:
        q=[r['scores'][v] for r in rows]
        out[v]={'hits':sum(x['hit'] for x in q),'ties':sum(x['tie'] for x in q),
                'labels':dict(Counter(x['constrained'] for x in q)),
                'free_hits':sum(x['free_hit'] for x in q) if v=='raw' else None,
                'invalid':sum(x['free_status']=='invalid' for x in q) if v=='raw' else None,
                'controls':{k:sum(x['controls'][k] for x in q) for k in q[0]['controls']}}
    paired={v:dict(Counter(f"{int(r['scores']['raw']['hit'])}{int(r['scores'][v]['hit'])}" for r in rows)) for v in d.VIEWS if v!='raw'}
    same={v:sum(r['scores']['raw']['row']==r['scores'][v]['row'] for r in rows) for v in ('alternate','relabel','assisted')}
    return {'stage':'6A-development-only','cases':len(rows),'views':out,'raw_vs_view':paired,'same_physical_row':same,
            'raw_by_group':{str(g):sum(r['scores']['raw']['hit'] for r in rows if r['group']==g) for g in range(4)},
            'forward_calls':sum(r['calls'] for r in rows),'processed_tokens':sum(r['tokens'] for r in rows)}


def validate_record(spec,view,rec,raw=None,eos=None,tok=None):
    first,steps,gen=rec['first'],rec['steps'],rec['generation']
    if (view=='raw') != (gen is not None) or not 1<=len(steps)<= (4 if view=='raw' else 1): raise ValueError('step count')
    if len(spec['legal_ids'])!=4 or len(set(spec['legal_ids']))!=4 or any(not 0<=j<VOCAB for j in spec['legal_ids']): raise ValueError('handle IDs')
    for i,s in enumerate(steps):
        if s['length']!=len(spec['input_ids'])+i or not 0<=s['top']<VOCAB or not math.isfinite(s['seconds']) or s['seconds']<0: raise ValueError('step metadata')
    if first['top']!=steps[0]['top'] or first['logits_sha256']!=steps[0]['logits_sha256']: raise ValueError('first step')
    if not all(math.isfinite(x) for x in first['legal_logits']+[first['top_logit'],first['log_normalizer'],first['legal_mass']]): raise ValueError('nonfinite')
    if len(first['legal_logits'])!=4 or max(first['legal_logits'])>first['top_logit'] or not 0<=first['legal_mass']<=1.000000000001: raise ValueError('first scores')
    if raw is not None:
        if len(raw)!=VOCAB*4: raise ValueError('vector size')
        x=np.frombuffer(raw,dtype='<f4')
        if not np.isfinite(x).all(): raise ValueError('nonfinite vector')
        actual=first_step(x,spec['legal_ids'])
        for k in actual:
            if k in ('log_normalizer','legal_mass'):
                if not math.isclose(actual[k],first[k],rel_tol=1e-12,abs_tol=1e-14): raise ValueError('derived probability')
            elif actual[k]!=first[k]: raise ValueError('vector mismatch')
    if gen is not None:
        if gen['ids']!=[s['top'] for s in steps]: raise ValueError('generation path')
        if eos is not None and (gen['stop']=='eos')!=(gen['ids'][-1] in eos): raise ValueError('stop')
        if tok is not None and gen!=decode_reply(tok,gen['ids'],eos): raise ValueError('decode mismatch')
