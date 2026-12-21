"""Bounded read-only inference and replay for interface methods."""
import hashlib
import math
import re
import time
from collections import Counter
import numpy as np
from . import design as d
from ..development.instrument import first_step
from ..r1.evidence import publish

VOCAB=151936
FULL=('perm0','perm1','perm2','perm3','assisted')

def sha(raw): return hashlib.sha256(raw).hexdigest()

class Engine:
    def __init__(self,model,tok,torch):
        self.model,self.tok,self.torch=model,tok,torch; self.calls=self.processed=0
        ids=model.generation_config.eos_token_id
        self.eos=sorted(set(([ids] if isinstance(ids,int) else list(ids))+[tok.eos_token_id]))
        if not self.eos or any(type(x) is not int or not 0<=x<len(tok) for x in self.eos): raise ValueError('EOS IDs')
    def forward(self,ids):
        t=self.torch
        if self.calls>=d.MAX_CALLS or not 1<=len(ids)<=d.MAX_SEQUENCE: raise RuntimeError('forward budget or sequence bound')
        self.calls+=1; self.processed+=len(ids); t.cuda.synchronize(0); start=time.perf_counter()
        with t.no_grad():
            x=t.tensor([ids],dtype=t.long,device='cuda:0')
            out=self.model(input_ids=x,attention_mask=t.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
            if tuple(out.logits.shape)!=(1,1,VOCAB): raise ValueError('logit shape')
            logits=out.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False)
        t.cuda.synchronize(0)
        if not np.isfinite(logits).all(): raise ValueError('nonfinite vector')
        if t.cuda.max_memory_reserved(0)>6*1024**3: raise RuntimeError('VRAM threshold')
        return logits,{'seconds':time.perf_counter()-start,'length':len(ids),'top':int(logits.argmax()),'logits_sha256':sha(logits.tobytes())}

def decode(tok,ids,eos):
    if not 1<=len(ids)<=d.MAX_GENERATION or any(i in eos for i in ids[:-1]): raise ValueError('generation length/stop')
    ended=ids[-1] in eos; content=ids[:-1] if ended else ids
    if any(not 0<=i<len(tok) for i in content): return {'ids':ids,'stop':'unassigned_id','text':''}
    if not ended and len(ids)!=d.MAX_GENERATION: raise ValueError('premature stop')
    return {'ids':ids,'stop':'eos' if ended else 'limit','text':tok.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)}

def observe(engine,sp,name):
    ids=sp['input_ids']; x,s=engine.forward(ids); steps=[s]; raw=None; first=None; gen=None
    if name=='reason':
        tokens=[s['top']]
        while tokens[-1] not in engine.eos and tokens[-1]<len(engine.tok) and len(tokens)<d.MAX_GENERATION:
            _,s=engine.forward(ids+tokens); steps.append(s); tokens.append(s['top'])
        gen=decode(engine.tok,tokens,engine.eos)
    else:
        first=first_step(x,sp['legal_ids'])
        if name in FULL: raw=x.tobytes()
    return {'first':first,'steps':steps,'generation':gen},raw

def check_record(sp,name,rec,raw,eos,tok=None):
    steps=rec['steps']; first=rec['first']; gen=rec['generation']
    if not 1<=len(steps)<=(d.MAX_GENERATION if name=='reason' else 1): raise ValueError('steps')
    for i,s in enumerate(steps):
        if s['length']!=len(sp['input_ids'])+i or not 0<=s['top']<VOCAB or not math.isfinite(s['seconds']) or s['seconds']<0 or not re.fullmatch('[0-9a-f]{64}',s['logits_sha256']): raise ValueError('step metadata')
    if name=='reason':
        if first is not None or raw is not None or gen is None or gen['ids']!=[s['top'] for s in steps] or any(i in eos for i in gen['ids'][:-1]): raise ValueError('generation path')
        if gen['stop'] not in ('eos','limit','unassigned_id') or (gen['stop']=='eos')!=(gen['ids'][-1] in eos) or (gen['stop']=='limit' and len(steps)!=d.MAX_GENERATION): raise ValueError('stop')
        if tok is not None and gen!=decode(tok,gen['ids'],eos): raise ValueError('decode mismatch')
        return
    if gen is not None or first is None or (raw is not None)!=(name in FULL): raise ValueError('record shape')
    if len(first['legal_logits'])!=len(sp['labels']) or len(set(sp['legal_ids']))!=len(sp['labels']): raise ValueError('legal count')
    if first['top']!=steps[0]['top'] or first['logits_sha256']!=steps[0]['logits_sha256']: raise ValueError('first link')
    if not all(math.isfinite(v) for v in first['legal_logits']+[first['top_logit'],first['log_normalizer'],first['legal_mass']]) or max(first['legal_logits'])>first['top_logit'] or not 0<=first['legal_mass']<=1.000000000001: raise ValueError('scores')
    if raw is not None:
        if len(raw)!=VOCAB*4: raise ValueError('vector length')
        x=np.frombuffer(raw,dtype='<f4')
        if not np.isfinite(x).all(): raise ValueError('vector finite')
        actual=first_step(x,sp['legal_ids'])
        for k,v in actual.items():
            if k in ('log_normalizer','legal_mass'):
                if not math.isclose(v,first[k],rel_tol=1e-12,abs_tol=1e-14): raise ValueError('probability replay')
            elif v!=first[k]: raise ValueError('vector replay')

def winning(values):
    idx=[i for i,x in enumerate(values) if x==max(values)]
    return (idx[0],len(idx)>1)

def parse_reason(gen,labels):
    if gen['stop']!='eos': return None
    match=re.fullmatch(r'Answer:\s*([ABCD])',gen['text'].strip().split('\n')[-1].strip())
    return labels.index(match[1]) if match else None

def score(c,specs,records):
    def pick(name):
        i,tie=winning(records[name]['first']['legal_logits']); return specs[name]['rows'][i],tie
    direct,t1=pick('perm0'); assisted,t2=pick('assisted')
    reason=parse_reason(records['reason']['generation'],c['labels'])
    sums=[0.0]*4; choices=[]; pties=0
    for k in range(4):
        name=f'perm{k}'; x=records[name]['first']['legal_logits']; choice,tie=pick(name); choices.append(choice); pties+=tie
        for row,v in zip(specs[name]['rows'],x,strict=True): sums[row]+=v
    q,t=winning(sums); perm=None if t else q
    wins=[0]*4; pairties=0
    for k in range(6):
        name=f'pair{k}'; row,tie=pick(name); pairties+=tie
        if not tie: wins[row]+=1
    q,t=winning(wins); pair=None if t else q
    chosen={'direct':direct,'reason':reason,'pairwise':pair,'permutation':perm,'assisted':assisted}
    calls=sum(len(x['steps']) for x in records.values()); tokens=sum(s['length'] for x in records.values() for s in x['steps'])
    method_calls={'direct':1,'reason':len(records['reason']['steps']),'pairwise':6,'permutation':4,'assisted':1}
    method_tokens={'direct':records['perm0']['steps'][0]['length'],'reason':sum(s['length'] for s in records['reason']['steps']),'pairwise':sum(records[f'pair{k}']['steps'][0]['length'] for k in range(6)),'permutation':sum(records[f'perm{k}']['steps'][0]['length'] for k in range(4)),'assisted':records['assisted']['steps'][0]['length']}
    return {'id':c['id'],'group':c['group'],'target':c['target'],'chosen':chosen,'hits':{k:v==c['target'] for k,v in chosen.items()},'direct_tie':t1,'assisted_tie':t2,'pair_ties':pairties,'permutation_ties':pties,'permutation_rows':choices,'pair_wins':wins,'reason_stop':records['reason']['generation']['stop'],'calls':calls,'tokens':tokens,'method_calls':method_calls,'method_tokens':method_tokens}

def summarize(rows):
    if [r['id'] for r in rows]!=list(range(d.N)): raise ValueError('coverage')
    result={}
    for method in d.METHODS:
        result[method]={'hits':sum(r['hits'][method] for r in rows),'invalid':sum(r['chosen'][method] is None for r in rows),'by_group':{g:sum(r['hits'][method] for r in rows if r['group']==g) for g in ('agreement','conflict')},'paired_vs_direct':dict(Counter(f'{int(r["hits"]["direct"])}{int(r["hits"][method])}' for r in rows)),'calls':sum(r['method_calls'][method] for r in rows),'processed_tokens':sum(r['method_tokens'][method] for r in rows)}
    return {'stage':'6C-development-only','cases':d.N,'methods':result,'controls':{'multiplicative':24,'additive':12,'uniform_expected':6},'direct_ties':sum(r['direct_tie'] for r in rows),'assisted_ties':sum(r['assisted_tie'] for r in rows),'pair_ties':sum(r['pair_ties'] for r in rows),'permutation_view_ties':sum(r['permutation_ties'] for r in rows),'permutation_all_same':sum(len(set(r['permutation_rows']))==1 for r in rows),'reason_stop':dict(Counter(r['reason_stop'] for r in rows)),'forward_calls':sum(r['calls'] for r in rows),'processed_tokens':sum(r['tokens'] for r in rows)}
