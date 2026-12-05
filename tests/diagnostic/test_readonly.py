import unittest
from collections import Counter
import numpy as np
from selfedit.diagnostic import design as d, measure as m
from selfedit.development.instrument import first_step
from selfedit.development.design import VOCAB

class TestReadOnly(unittest.TestCase):
    def setUp(self): self.cases=d.panels()
    def test_frozen_and_balanced(self):
        self.assertEqual(self.cases,d.panels()); d.validate(self.cases)
        self.assertEqual(len({(c['reference'],*sorted(c['values'])) for c in self.cases}),48)
        self.assertEqual(Counter(c['labels'][c['target_row']] for c in self.cases),dict.fromkeys(d.LABELS,12))
        self.assertEqual(Counter(c['target_row'] for c in self.cases),dict.fromkeys(range(4),12))
    def test_correct_math_and_relabel(self):
        for c in self.cases:
            for view in ('raw','alternate','relabel'):
                self.assertEqual(d.controls(c,view)['multiplicative'],d.labels(c,view)[c['target_row']])
            self.assertEqual(d.controls(c,'assisted')['feature_max'],c['labels'][c['target_row']])
            self.assertEqual(d.controls(c,'compare')['direction_rule'],c['labels'][c['target_row']])
            self.assertTrue(all(a!=b for a,b in zip(c['labels'],c['relabeled'])))
            self.assertEqual(d.render(c,'mask').count('  ?'),4); self.assertIn('Reference: ?',d.render(c,'mask'))
    def test_format_and_scope(self):
        from fractions import Fraction
        for c in self.cases:
            raw=d.render(c,'raw'); alt=d.render(c,'alternate')
            for a,b in zip(raw.splitlines()[-5:-1],alt.splitlines()[-5:-1]):
                la,x=a.split(); lb,y=b.split(); self.assertEqual(la,lb)
                self.assertEqual(Fraction(x)* (1000 if c['decimal'] else 1),Fraction(y)*(1 if c['decimal'] else 1000))
        self.assertEqual(d.POLICY['retention'],'no edits'); self.assertEqual(48*(6+3),432)
    def test_altered_gold_rejected(self):
        self.cases[0]['target_row']=(self.cases[0]['target_row']+1)%4
        with self.assertRaises(ValueError): d.validate(self.cases)
    def test_scoring_and_vector_tamper(self):
        spec={'legal_ids':[1,2,3,4],'input_ids':[10,11]}; x=np.zeros(VOCAB,dtype='<f4'); x[2]=3
        first=first_step(x,spec['legal_ids']); rec={'first':first,'steps':[{'length':2,'top':2,'seconds':0.,'logits_sha256':first['logits_sha256']}],'generation':None}
        m.validate_record(spec,'assisted',rec,x.tobytes())
        self.assertEqual(m.score(self.cases[0],'assisted',rec)['constrained'],'B')
        x[7]=1
        with self.assertRaises(ValueError): m.validate_record(spec,'assisted',rec,x.tobytes())
    def test_truncation_never_counts_as_free_hit(self):
        c=self.cases[0]; gold=c['labels'][c['target_row']]; rec={'first':{'legal_logits':[1.,2.,3.,4.]},'generation':{'text':gold,'stop':'limit'}}
        r=m.score(c,'raw',rec); self.assertFalse(r['free_hit']); self.assertEqual(r['free_status'],'invalid')
    def test_summary_all_cases_and_paired_rows(self):
        rows=[]
        for c in self.cases:
            scores={}
            for v in d.VIEWS:
                gold=d.labels(c,v)[c['target_row']]; rec={'first':{'legal_logits':[float(l==gold) for l in d.LABELS]},'generation':{'text':gold,'stop':'eos'} if v=='raw' else None}; scores[v]=m.score(c,v,rec)
            rows.append({'id':c['id'],'group':c['group'],'scores':scores,'calls':7,'tokens':30})
        s=m.summary(rows); self.assertEqual(s['views']['raw']['hits'],48); self.assertEqual(s['same_physical_row']['relabel'],48); self.assertEqual(s['forward_calls'],336)
        with self.assertRaises(ValueError): m.summary(rows[:-1])

if __name__=='__main__': unittest.main()
