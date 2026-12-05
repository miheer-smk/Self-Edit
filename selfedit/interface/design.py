"""Fresh, deterministic numerical problems; no previous observations consulted."""
from fractions import Fraction
from itertools import combinations
from collections import Counter
import random
from ..r1.evidence import digest
from ..diagnostic.design import fold, feature, panels as previous_panels

LABELS='ABCD'
SEED=62061
N=24
SCHEMA='selfedit.interface24.v1'
ACTION='APPROVE INTERFACE24'
MAX_GENERATION=96
MAX_INPUT=252
MAX_SEQUENCE=MAX_INPUT+MAX_GENERATION
MAX_CALLS=N*(4+6+1+MAX_GENERATION)
MAX_BYTES=100_000_000
METHODS=('direct','reason','pairwise','permutation','assisted')
PAIR=list(combinations(range(4),2))
PRIOR={'plan':'04f7f1e3b9810db5b4e384f66d5cd1602975a05dfe4063ed50a11fe15c471364','manifest':'98ca0403ceca8a0a7a200f366c5b2f2b873044d94cb56ec4f87c93482dadc402','source':'9d8a795814d1d8038facb29549dcd5887f59eb037b3daa92ae7099bade51d63c'}
POLICY={'stage':'6C-development-only','seed':SEED,'panels':N,'methods':list(METHODS),'generation_cap':MAX_GENERATION,'max_input':MAX_INPUT,'max_sequence':MAX_SEQUENCE,'max_calls':MAX_CALLS,'max_bytes':MAX_BYTES,'precision':'BF16','retention':'no edits','sampling':False,'retry':False,'pairwise':'all six, unique maximum wins; tied pair gives no win','permutation':'four cyclic labelings, mean logits per physical row; ties abstain','direct':'legal argmax A-D, ties first label','reason':'EOS and final Answer: X line required','assisted':'precomputed rounded fold, choose largest; separate from unaided'}

def rng(*args): return random.Random(int(digest([SCHEMA,SEED,*args]),16))

def panels():
    cases=[]
    for group in ('agreement','conflict'):
        positions=list(range(4))*3; gold=list(LABELS)*3
        rng(group,'positions').shuffle(positions); rng(group,'labels').shuffle(gold)
        for i in range(12):
            r=rng(group,i)
            low=group=='conflict' or i<6
            t=r.randint(45,77) if low else r.randint(140,210)
            if group=='conflict':
                upper=[x for x in range(101,240) if x-100>100-t and fold(x,100)<fold(t,100)]
                a=r.choice(upper)
                pool=[x for x in range(80,121) if x not in (100,a,t) and fold(x,100)<fold(t,100) and abs(x-100)<a-100]
                others=[a]+r.sample(pool,2)
            else:
                pool=[x for x in range(55,180) if x not in (100,t) and fold(x,100)<fold(t,100) and abs(x-100)<abs(t-100)]
                others=r.sample(pool,3)
            r.shuffle(others); others.insert(positions[i],t)
            ref=100*r.randint(111,199); vals=[x*ref//100 for x in others]
            labels=[x for x in LABELS if x!=gold[i]]; r.shuffle(labels); labels.insert(positions[i],gold[i])
            cases.append({'group':group,'reference':ref,'values':vals,'labels':labels,'target':positions[i]})
    rng('order').shuffle(cases)
    for i,c in enumerate(cases): c['id']=i
    validate(cases); return cases

def validate(cases):
    if len(cases)!=N or [c['id'] for c in cases]!=list(range(N)): raise ValueError('panel coverage')
    seen=set(); old={(c['reference'],tuple(sorted(c['values']))) for c in previous_panels()}
    for group in ('agreement','conflict'):
        s=[c for c in cases if c['group']==group]
        if len(s)!=12 or Counter(c['target'] for c in s)!=Counter({i:3 for i in range(4)}) or Counter(c['labels'][c['target']] for c in s)!=Counter({x:3 for x in LABELS}): raise ValueError('unbalanced groups')
    for c in cases:
        r,v,t=c['reference'],c['values'],c['target']; key=(r,tuple(sorted(v)))
        if key in seen or key in old or len(v)!=4 or len(set(v))!=4 or min(v)<=0 or r<=0 or set(c['labels'])!=set(LABELS): raise ValueError('duplicate or malformed')
        seen.add(key)
        f=[fold(x,r) for x in v]; a=[abs(x-r) for x in v]; rounded=[Fraction(feature(x,r)) for x in v]
        if f.count(max(f))!=1 or f[t]!=max(f) or a.count(max(a))!=1 or rounded.count(max(rounded))!=1 or rounded[t]!=max(rounded): raise ValueError('ambiguous target')
        if (a[t]==max(a))!=(c['group']=='agreement'): raise ValueError('stratum mismatch')

def lab(c,shift): return [LABELS[(LABELS.index(x)+shift)%4] for x in c['labels']]
def table(labels,values): return '\n'.join(f'{a}  {b}' for a,b in zip(labels,values,strict=True))
def prompt_map(c):
    r,v=c['reference'],c['values']; base='Which value differs from the reference by the greatest multiplicative factor, either above or below? For each value x and reference r, the factor is max(x/r, r/x).\nReference: '+str(r)+'\n'
    out={}
    for k in range(4): out[f'perm{k}']={'prompt':base+table(lab(c,k),v)+'\nReply with exactly one identifier.','labels':list(LABELS),'rows':[lab(c,k).index(x) for x in LABELS]}
    out['reason']={'prompt':base+table(c['labels'],v)+'\nCalculate and compare the four factors step by step. End your reply with a separate line Answer: X, replacing X with the chosen identifier.','labels':[],'rows':[]}
    for k,(i,j) in enumerate(PAIR):
        rows=[i,j] if (c['id']+k)%2==0 else [j,i]
        out[f'pair{k}']={'prompt':base+table('AB',[v[q] for q in rows])+'\nReply with exactly one identifier.','labels':['A','B'],'rows':rows}
    out['assisted']={'prompt':'The multiplicative distances from a reference have already been calculated for each value. Choose the identifier with the largest calculated distance.\n'+table(c['labels'],[feature(x,r) for x in v])+'\nReply with exactly one identifier.','labels':list(LABELS),'rows':[c['labels'].index(x) for x in LABELS]}
    return out

def compile_case(tok,c):
    out={}
    for name,s in prompt_map(c).items():
        text=tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':s['prompt']}],tokenize=False,add_generation_prompt=True)
        ids=tok.encode(text,add_special_tokens=False); legal=[]
        if not 1<=len(ids)<=MAX_INPUT or any(not 0<=i<151936 for i in ids): raise ValueError('input length or ID')
        for label in s['labels']:
            one=tok.encode(label,add_special_tokens=False)
            if len(one)!=1 or tok.encode(text+label,add_special_tokens=False)!=ids+one or tok.decode(one)!=label: raise ValueError('label boundary')
            legal+=one
        if len(set(legal))!=len(legal) or any(not 0<=i<151936 for i in legal): raise ValueError('label IDs')
        out[name]={**s,'text':text,'input_ids':ids,'legal_ids':legal}
    return out
