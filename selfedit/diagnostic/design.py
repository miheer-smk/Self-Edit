"""Frozen synthetic numerical panels; no model, checkpoint or prior outcomes accessed."""
import random
from fractions import Fraction
from collections import Counter
from ..r1.evidence import digest
from ..development.design import LABELS

VIEWS = ('compare', 'raw', 'alternate', 'assisted', 'mask', 'relabel')
SEED = 61027
N = 48
ACTION = 'APPROVE READONLY48'
POLICY = {'stage':'6A-development-only', 'seed':SEED, 'panels':N,
          'views':list(VIEWS), 'free_views':['raw'], 'max_calls':432,
          'max_input':252, 'max_free':4, 'max_bytes':80_000_000,
          'precision':'bfloat16', 'retention':'no edits', 'retry':False,
          'full_first_vectors':['raw','assisted']}
PRIOR = {'plan':'d57500500d9035a014448a531f195df6e6ab93850400ab9a307c4c73716c22b0',
         'manifest':'76eb7309af383262bf392bd9b3dc9e6a978b55c4038a05de39ddc7cdbff2f092'}

def rng(*parts):
    return random.Random(int(digest(['selfedit.6A.v1',SEED,*parts]),16))

def fold(v, ref):
    return max(Fraction(v,ref),Fraction(ref,v))

def feature(v, ref):
    # exact integer rounding, ties to even; display in thousandths
    u = round(fold(v,ref)*1000)
    return f'{u//1000}.{u%1000:03d}'

def panels():
    cases=[]
    for group,(lo,hi) in enumerate(((20,30),(42,53),(185,220),(340,440))):
        pos=list(range(4))*3; gold=list(LABELS)*3
        rng('pos',group).shuffle(pos); rng('label',group).shuffle(gold)
        strata=[(bool(i%2),bool((i//2)%2)) for i in range(12)]
        rng('strata',group).shuffle(strata)
        for i in range(12):
            r=rng('numbers',group,i); decimal,wide=strata[i]
            target=r.randint(lo,hi); ref=100*r.randint(7,97)
            domain=range(55,180) if wide else range(85,116)
            pool=[j for j in domain if j != 100 and j != target and fold(j,100)<fold(target,100)]
            foils=r.sample(pool,3); nums=foils[:]; nums.insert(pos[i],target)
            values=[j*ref//100 for j in nums]
            labels=[x for x in LABELS if x!=gold[i]]; rng('foil-labels',group,i).shuffle(labels); labels.insert(pos[i],gold[i])
            shift=rng('relabel',group,i).randint(1,3)
            other=[LABELS[(LABELS.index(x)+shift)%4] for x in labels]
            cases.append({'group':group,'direction':'min' if target<100 else 'max','reference':ref,
                'values':values,'labels':labels,'relabeled':other,'target_row':pos[i],
                'decimal':decimal,'wide':wide})
    rng('case-order').shuffle(cases)
    for i,c in enumerate(cases): c['id']=i
    validate(cases)
    return cases

def validate(cases):
    if len(cases)!=N or [c['id'] for c in cases]!=list(range(N)): raise ValueError('case count/order')
    for g in range(4):
        subset=[c for c in cases if c['group']==g]
        if (len(subset)!=12 or Counter(c['target_row'] for c in subset)!=Counter({i:3 for i in range(4)})
          or Counter(c['labels'][c['target_row']] for c in subset)!=Counter({x:3 for x in LABELS})
          or sum(c['decimal'] for c in subset)!=6 or sum(c['wide'] for c in subset)!=6): raise ValueError('strata')
    for c in cases:
        v,ref,t=c['values'],c['reference'],c['target_row']
        if len(set(v))!=4 or min(v)<=0 or ref<=0: raise ValueError('values')
        if (len(v)!=4 or any(fold(v[t],ref)<=fold(x,ref) for j,x in enumerate(v) if j!=t)
            or v[t]!=(min(v) if c['direction']=='min' else max(v))): raise ValueError('ambiguous target')
        if any(Fraction(feature(v[t],ref))<=Fraction(feature(x,ref)) for j,x in enumerate(v) if j!=t): raise ValueError('feature tie')
        if set(c['labels'])!=set(LABELS) or set(c['relabeled'])!=set(LABELS) or any(a==b for a,b in zip(c['labels'],c['relabeled'])): raise ValueError('labels')

def labels(c, view): return c['relabeled'] if view=='relabel' else c['labels']

def render(c, view):
    if view not in VIEWS: raise ValueError('view')
    ref,v=c['reference'],c['values']
    dec=c['decimal'] != (view=='alternate')
    def fmt(x): return f'{x//1000}.{x%1000:03d}' if dec else str(x)
    if view=='compare':
        intro=f'Choose the identifier with the {"smallest" if c["direction"]=="min" else "largest"} numerical value.'
        vals=[fmt(x) for x in v]
    elif view=='assisted':
        intro='The multiplicative distances from a reference have already been calculated for each value. Choose the identifier with the largest calculated distance.'
        vals=[feature(x,ref) for x in v]
    else:
        intro=('Which value differs from the reference by the greatest multiplicative factor, either above or below? '
               'For each value x and reference r, the factor is max(x/r, r/x).\nReference: '+ ('?' if view=='mask' else fmt(ref)))
        vals=['?']*4 if view=='mask' else [fmt(x) for x in v]
    return intro+'\n'+'\n'.join(f'{a}  {b}' for a,b in zip(labels(c,view),vals))+'\nReply with exactly one identifier.'

def controls(c, view):
    lab=labels(c,view); v=c['values']; ref=c['reference']
    result={'fixed_A':'A','first_row':lab[0]}
    if view=='mask': return result
    if view=='assisted':
        result['feature_max']=lab[max(range(4),key=lambda j:Fraction(feature(v[j],ref)))]; return result
    result.update(maximum=lab[v.index(max(v))],minimum=lab[v.index(min(v))],
                  additive=lab[max(range(4),key=lambda j:abs(v[j]-ref))],
                  multiplicative=lab[max(range(4),key=lambda j:fold(v[j],ref))])
    if view=='compare': result['direction_rule']=lab[v.index(min(v) if c['direction']=='min' else max(v))]
    return result

def freeze(source_sha):
    return {'schema':'selfedit.readonly48.v1','archive':source_sha,'policy':POLICY,'prior':PRIOR,'cases':panels()}
