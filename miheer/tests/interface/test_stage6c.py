import tempfile
import unittest
from pathlib import Path
from fractions import Fraction
import numpy as np
from selfedit.interface import design as d, measure as m, review as r
from selfedit.comparison import protocol as p
from selfedit.r1.evidence import publish,inventory

class FakeTok:
    def __len__(self): return 151665
    def apply_chat_template(self,msgs,**kw): return '\n'.join(x['content'] for x in msgs)+'\nassistant\n'
    def encode(self,text,**kw):
        # Use a reversible token scheme for the boundary, compact prefix for long prompts.
        if len(text)==1: return [ord(text)]
        if text.endswith('\nassistant\n'): return [1000,1001]
        if text[-1:] in d.LABELS and text[:-1].endswith('\nassistant\n'): return [1000,1001,ord(text[-1])]
        raise ValueError('unsupported mock input')
    def decode(self,ids,**kw): return ''.join(chr(i) for i in ids)

class InterfaceTests(unittest.TestCase):
    def test_panels(self):
        cases=d.panels(); self.assertEqual(cases,d.panels()); d.validate(cases)
        self.assertEqual(sum(c['group']=='conflict' for c in cases),12)
        for c in cases:
            v,r,t=c['values'],c['reference'],c['target']
            self.assertEqual(max(range(4),key=lambda j:d.fold(v[j],r)),t)
            self.assertEqual(max(range(4),key=lambda j:abs(v[j]-r))==t,c['group']=='agreement')
    def test_permutation_and_pair_coverage(self):
        for c in d.panels():
            sp=d.compile_case(FakeTok(),c)
            self.assertEqual(len(sp),12)
            self.assertEqual({tuple(sorted(sp[f'pair{k}']['rows'])) for k in range(6)},set(d.PAIR))
            for j in range(4):
                self.assertEqual({sp[f'perm{k}']['rows'].index(j) for k in range(4)},set(range(4)))
    def test_reason(self):
        self.assertEqual(m.parse_reason({'stop':'eos','text':'calculations\nAnswer: B'},list('DCBA')),2)
        for s in [{'stop':'limit','text':'Answer: B'},{'stop':'eos','text':'Answer: B or C'},{'stop':'eos','text':'B'},{'stop':'eos','text':''}]:
            self.assertIsNone(m.parse_reason(s,list('ABCD')))
    def test_scores_mapping(self):
        c=d.panels()[0]; sp=d.compile_case(FakeTok(),c); records,_=records_for(c,sp)
        row=m.score(c,sp,records); self.assertTrue(all(row['hits'].values()))
        self.assertEqual(row['calls'],11+len(records['reason']['steps'])); self.assertEqual(row['method_calls']['permutation'],4)
        self.assertEqual(row['pair_wins'][c['target']],3)
        for k in range(6): records[f'pair{k}']['first']['legal_logits']=[0,0]
        self.assertIsNone(m.score(c,sp,records)['chosen']['pairwise'])
        for k in range(4): records[f'perm{k}']['first']['legal_logits']=[0]*4
        self.assertIsNone(m.score(c,sp,records)['chosen']['permutation'])
    def test_greedy_generation_observation(self):
        c=d.panels()[0]; sp=d.compile_case(FakeTok(),c)['reason']
        text='Answer: '+c['labels'][c['target']]; seq=[ord(x) for x in text]+[151645]
        class FakeEngine:
            tok=FakeTok(); eos=[151643,151645]; calls=0
            def forward(self,ids):
                x=np.zeros(m.VOCAB,dtype='<f4'); x[seq[self.calls]]=1; self.calls+=1
                return x,{'seconds':0.01,'length':len(ids),'top':int(x.argmax()),'logits_sha256':m.sha(x.tobytes())}
        engine=FakeEngine(); rec,raw=m.observe(engine,sp,'reason')
        m.check_record(sp,'reason',rec,raw,engine.eos,engine.tok)
        self.assertEqual(m.parse_reason(rec['generation'],c['labels']),c['target'])
        self.assertEqual(engine.calls,len(seq))
    def test_vector_tampering(self):
        c=d.panels()[0]; sp=d.compile_case(FakeTok(),c); rec,raw=records_for(c,sp)
        m.check_record(sp['perm0'],'perm0',rec['perm0'],raw['perm0'],[151643,151645])
        rec['perm0']['first']['legal_logits'][0]+=0.125
        with self.assertRaises(ValueError): m.check_record(sp['perm0'],'perm0',rec['perm0'],raw['perm0'],[151643,151645])
    def test_full_synthetic_replay(self):
        # Mocked observations only. No model or CUDA used. Full file/score path.
        cases=d.panels(); specs=[d.compile_case(FakeTok(),c) for c in cases]
        hashes={n:'0'*64 for n in p.FILES}; hashes['model.safetensors']=p.WEIGHTS
        expected={'parameter/mock':{'shape':[1],'sha256':'0'*64}}
        state={'parameter/mock':{**expected['parameter/mock'],'dtype':'torch.bfloat16','device':'cuda:0'},'buffer/model.rotary_emb.inv_freq':{}}
        plan=r.freeze('1'*64,hashes,expected,specs)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); key=publish(root/'plan.json',plan)
            publish(root/'release.json',{'plan_sha':key,'phrase':d.ACTION+' '+key,'scope':'read-only reasoning interface'})
            publish(root/'before.json',state); publish(root/'after.json',state)
            publish(root/'runtime.json',{'revision':p.REVISION,'source':plan['archive'],'eos':[151643,151645],'tokenizer_size':151665,'gpu':'NVIDIA GeForce RTX 4060 Laptop GPU','deterministic':True,'seed_torch':11,'seed_numpy':12})
            rows=[]
            for c,sp in zip(cases,specs):
                folder=root/f'panel-{c["id"]:02d}'; folder.mkdir(); publish(folder/'inputs.json',sp)
                records,raw=records_for(c,sp)
                for n,rec in records.items():
                    publish(folder/f'{n}.json',rec)
                    if n in raw: (folder/f'{n}.f32').write_bytes(raw[n])
                row=m.score(c,sp,records); publish(folder/'result.json',row); rows.append(row)
            totals=m.summarize(rows); publish(root/'summary.json',totals)
            publish(root/'status.json',{'status':'complete','cases':24,'calls':totals['forward_calls'],'seconds':1.0,'peak_reserved':1})
            man=publish(root/'manifest.json',{'schema':d.SCHEMA,'status':'complete','entries':inventory(root)['entries']})
            self.assertEqual(r.verify(root,man,key),totals)
            self.assertEqual(r.reconstruct(root,plan,FakeTok()),totals)
            self.assertTrue(all(x['hits']==24 for x in totals['methods'].values()))
            (root/'unexpected').write_bytes(b'x')
            with self.assertRaises(ValueError): r.verify(root,man,key)

def records_for(c,sp):
    records={}; raw={}
    for name,s in sp.items():
        if name=='reason':
            text='Answer: '+c['labels'][c['target']]; ids=[ord(x) for x in text]+[151645]
            records[name]={'first':None,'steps':[{'seconds':0.01,'length':len(s['input_ids'])+i,'top':t,'logits_sha256':'0'*64} for i,t in enumerate(ids)], 'generation':{'ids':ids,'stop':'eos','text':text}}
        else:
            # Correct winner in every pair by exact multiplicative distance.
            winner=max(s['rows'],key=lambda j:d.fold(c['values'][j],c['reference']))
            j=s['rows'].index(winner); x=np.zeros(m.VOCAB,dtype='<f4'); x[s['legal_ids'][j]]=3
            first=m.first_step(x,s['legal_ids'])
            records[name]={'first':first,'steps':[{'seconds':0.01,'length':len(s['input_ids']),'top':first['top'],'logits_sha256':first['logits_sha256']}],'generation':None}
            if name in m.FULL: raw[name]=x.tobytes()
    return records,raw

if __name__=='__main__': unittest.main()
