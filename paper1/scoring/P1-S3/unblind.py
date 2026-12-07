"""Read-only replay of P1-S3. Run: python unblind.py INPUT_DIRECTORY OUTPUT_DIRECTORY"""
import sys, json, hashlib, zipfile, re, csv, collections
from pathlib import Path
p=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def load(name,expected):
 b=(p/name).read_bytes(); assert sha(b)==expected,name; return b
key=load('private_answer_key.json','8ebe4cdf7d055a4e700ec018d619a690f80f1e4958ccbcb7c38f2db2e441bf6c')
jud=load('P1-S2_blinded_judgments.json','6cd2d221ed84e288aec3d173221570103f0f3c24c8e338611216cb6d9c6f642f')
packet=load('review_packet.txt','b88ae2c006aa148d31cee92cbcd7f3073da700cfa7b0c8e38b6e6357a9c942d4')
n4=list(p.glob('P1-N4H_Evidence_20261207-104536*.zip')); assert len(n4)==1
with zipfile.ZipFile(n4[0]) as z:
 assert z.testzip() is None
 summary=json.loads(z.read('summary.json'))
 assert summary['private_key_sha256']==sha(key) and summary['blinded_packet_sha256']==sha(packet)
 assert sha(z.read('audit_scoring.py'))==summary['source_sha256'] and sha(z.read('analysis_plan.json'))==summary['plan_sha256']
 pops={r['benchmark']:r['population_counts'] for r in summary['benchmark_results']}
k=json.loads(key); j=json.loads(jud); km={a['case_id']:a for a in k}; assert len(k)==len(km)==96
models=['Llama-3.2-1B-Instruct','Llama-3.2-3B-Instruct']
strata=collections.Counter((a['benchmark'],a['joint_score']) for a in k); assert len(strata)==8 and set(strata.values())=={12}
assert len({(a['benchmark'],a['sample_index'],a['format_sha256']) for a in k})==96
for a in k:
 assert {a['model_A'],a['model_B']}==set(models)
 scores={a['model_'+s]:a['published_score_'+s] for s in 'AB'}; assert ''.join(str(scores[m]) for m in models)==a['joint_score']
parsed={}
for block in re.split(r'^={70}\r?$',packet.decode('utf-8'),flags=re.M)[1:]:
 m=re.search(r'(AUDIT-\d+)\r\n([^\r\n]+).*?\r\nRESPONSE A:\r\n(.*?)\r\n\r\nRESPONSE B:\r\n(.*)',block,re.S); assert m
 i,b,a,c=m.groups(); assert i not in parsed; parsed[i]=(b,a.strip(),c.strip())
assert set(parsed)==set(km)
flags={i for f in j['reference_answer_concerns'] for i in f['audit_ids']}
rows=[]; seen=set()
for x in j['judgments']:
 i,s=x['audit_id'],x['response']; a=km[i]; b,ra,rb=parsed[i]; assert s in 'AB' and len(s)==1 and (i,s) not in seen; seen.add((i,s))
 assert b==a['benchmark']==f"mmlu.{x['benchmark']}.parquet"
 assert sha((ra if s=='A' else rb).encode())==x['response_text_sha256']
 v=a['published_score_'+s]; t=x['judgment']; assert t in ('C','I','U') and v in (0,1)
 status='unresolved' if t=='U' else 'agreement' if v==int(t=='C') else 'disagreement'
 rows.append({**x,'model':a['model_'+s],'published_score':v,'joint_score':a['joint_score'],'sample_index':a['sample_index'],'format_sha256':a['format_sha256'],'comparison':status,'reference_concern':i in flags,'pair_population_weight':pops[b][a['joint_score']]/12})
assert seen=={(i,s) for i in km for s in 'AB'}
def matrix(rs,weighted=False):
 return {t:{str(v):sum((r['pair_population_weight'] if weighted else 1) for r in rs if r['judgment']==t and r['published_score']==v) for v in (0,1)} for t in ('C','I','U')}
report={'stage':'P1-S3','status':'COMPLETE_PRELIMINARY_AI_UNBLINDING','input_hashes':{'private_answer_key.json':sha(key),'P1-S2_blinded_judgments.json':sha(jud),'review_packet.txt':sha(packet),n4[0].name:sha(n4[0].read_bytes())},'response_hashes_verified':len(rows),'pairs':len(k),'responses':len(rows),'strata':[{'benchmark':b,'joint_score':s,'n':n,'population':pops[b][s]} for (b,s),n in sorted(strata.items())],'matrix':matrix(rows),'by_benchmark':{b:matrix([r for r in rows if r['benchmark']==b]) for b in sorted({r['benchmark'] for r in rows})},'by_model':{m:matrix([r for r in rows if r['model']==m]) for m in models},'excluding_reference_flagged_pairs':matrix([r for r in rows if not r['reference_concern']]),'reference_flagged_pairs':len(flags),'reference_flagged_unique_question_ids':len({(km[i]['benchmark'],km[i]['sample_index']) for i in flags}),'unique_question_ids_by_benchmark':{b:len({a['sample_index'] for a in k if a['benchmark']==b}) for b in pops},'determinate_disagreements':[r for r in rows if r['comparison']=='disagreement'],'limitations':['Single AI reviewer; not independent human validation.','U is not an incorrect answer and is not a proven extractor error.','Stratified sample; raw counts are not population error rates.','Published binary scores are compared to supplied-reference judgments; closest_answer itself is absent from the key.','Reference concerns are preliminary and were flagged before unblinding.','No source Parquet replay or generation/inference.']}
report['exploratory_weighted_percent_by_benchmark_model']={}
for b in pops:
 report['exploratory_weighted_percent_by_benchmark_model'][b]={}
 for m in models:
  rr=[r for r in rows if 'mmlu.'+r['benchmark']+'.parquet'==b and r['model']==m]; assert len(rr)==48
  counts=matrix(rr,True); total=sum(pops[b].values()); assert abs(sum(sum(v.values()) for v in counts.values())-total)<1e-7
  report['exploratory_weighted_percent_by_benchmark_model'][b][m]={t:{v:100*x/total for v,x in vs.items()} for t,vs in counts.items()}
(out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with (out/'unblinded_comparison.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(report['matrix'],indent=2))
