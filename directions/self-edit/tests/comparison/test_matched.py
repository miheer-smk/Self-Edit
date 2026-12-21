import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from selfedit.comparison import protocol as p
from selfedit.diagnostic import design as d

class MatchedTests(unittest.TestCase):
    def test_catalog_exact_bytes_and_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'weights'; data=b'\x80\x3f\x00\x40'; name='model.embed_tokens.weight'
            h=json.dumps({name:{'dtype':'BF16','shape':[1,2],'data_offsets':[0,4]}}).encode()
            f.write_bytes(len(h).to_bytes(8,'little')+h+data)
            got=p.tensor_catalog(f,True)
            self.assertEqual(got['parameter/'+name],{'shape':[1,2],'sha256':hashlib.sha256(data).hexdigest()})
            self.assertEqual(got['parameter/lm_head.weight'],got['parameter/'+name])
            f.write_bytes(f.read_bytes()+b'x')
            with self.assertRaises(ValueError): p.tensor_catalog(f,True)
    def test_state_identity(self):
        expected={'parameter/a':{'shape':[1],'sha256':'x'}}
        state={'parameter/a':{**expected['parameter/a'],'dtype':'torch.bfloat16','device':'cuda:0'},'buffer/model.rotary_emb.inv_freq':{}}
        p.state_check(state,expected)
        state['parameter/a']['sha256']='y'
        with self.assertRaises(ValueError): p.state_check(state,expected)
    def test_paired_counts(self):
        def rows(mod): return [{'id':i,'scores':{v:{'hit':i%mod==0} for v in d.VIEWS}} for i in range(48)]
        result=p.compare(rows(3),rows(2))['raw']
        self.assertEqual(result,{'small_hits':16,'large_hits':24,'paired':{'00':16,'01':16,'10':8,'11':8},'delta_hits':8})
        with self.assertRaises(ValueError): p.compare(rows(3)[:-1],rows(2))
    def test_frozen_cases_and_inputs(self):
        specs=[{'input':i} for i in range(48)]
        f=p.freeze('x',{}, {},specs)
        self.assertEqual(f['cases'],d.panels()); self.assertEqual(f['parent_plan'],p.A_PLAN)
        self.assertEqual(len(f['input_digests']),48)
        specs[0]['input']=99
        self.assertNotEqual(f,p.freeze('x',{}, {},specs))
