"""Stage 7B: fixed read-only functional weakness screen; no edits or training."""
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import stage7a as a
DEV=a.DEV
OUT=DEV/'evidence'/'SELF-EDIT-Stage7B-weakness36-v1'
PARENT_PLAN='b2ed3fbc3657a3dae8e2d7f3166fc356e15022a7a89bbee72fb06b2212083648'
PARENT_MANIFEST='a688b7c4f6ae5e9520297638fd3875a11d0093775223db4006ac9e8181ba9834'
PARENT_SOURCE='55e94072d639d1b53910cfdbc7b6b0b4eb79b4de4f2658b1c0da58d33815dcdd'
SCHEMA='selfedit.weakness36.v1'; ACTION='APPROVE WEAKNESS36'; N=36; VIEWS=144; MAX_BYTES=95_000_000
require=a.require; sha=a.sha; save=a.save; load=a.load
# Each family contains a minimal premise change and two wording variants of the question.
# Correct semantic option changes between variants. All examples are invented, no external data.
FAMILIES=[
('rule', 'A club admits guests with a blue pass, except guests on the blocked list. A blocked guest may enter only with a written override. Nila has a blue pass and is blocked. {p}', 'What is the correct admission decision for Nila?', 'Under these rules, how should the club handle Nila?', ['Admit her','Refuse entry','Ask for a blue pass','Admit only without a pass'], ['Nila has a written override.','Nila has no written override.'], [0,1]),
('rule', 'A parcel is sent by air if urgent, by rail otherwise. Fragile parcels go by road regardless of urgency, unless they are marked medical, in which case air takes precedence. This parcel is urgent and fragile. {p}', 'How is this parcel sent?', 'Which transport method follows the stated rules?', ['Air','Road','Rail','No transport'], ['It is marked medical.','It is not marked medical.'], [0,1]),
('rule', 'A request goes to the specialist if it concerns safety. Otherwise it goes to the finance team if it concerns money, and to the general desk if neither applies. A request with an incomplete form is returned before routing. This request concerns safety and money. {p}', 'Where should this request go first?', 'Which initial destination is required?', ['Specialist','Returned to sender','Finance team','General desk'], ['The form is complete.','The form is incomplete.'], [0,1]),
('rule', 'Library books may be renewed if not reserved. Reference books may never be renewed. An ordinary reserved book may be renewed only with the reserving reader\'s consent. This is an ordinary reserved book. {p}', 'What should happen to the renewal request?', 'Which renewal decision satisfies the rules?', ['Renew it','Reject renewal','Classify it as reference','Require the book to be unreserved even with consent'], ['The reserving reader consents.','The reserving reader does not consent.'], [0,1]),
('rule', 'An application is accepted when signed and dated. An unsigned application is returned. A signed but undated application is held for clarification. Duplicate applications are discarded even if signed and dated. This application is signed but undated. {p}', 'What should happen to the application?', 'Which action is mandated by the instructions?', ['Hold for clarification','Discard','Accept','Return as unsigned'], ['It is not a duplicate.','It is a duplicate.'], [0,1]),
('rule', 'A badge permits access to the lab only while active. Visitors with active badges must also have an escort. Staff with active badges need no escort. Dev has an active badge and no escort. {p}', 'May Dev enter the lab?', 'Which access decision follows the policy?', ['Yes, enter','No, an escort is required','No, the badge is inactive','Yes, only after the badge is deactivated'], ['Dev is staff.','Dev is a visitor.'], [0,1]),
('tracking', 'Asha put a brass key in the red box and a silver key in the green box. Ben exchanged the contents of the two boxes. Chen then took the contents of the red box and put them in the drawer. {p}', 'Where is the brass key now?', 'Find the final location of the brass key.', ['Green box','Shelf','Red box','Drawer'], ['Nobody moved the green box contents afterward.','Chen then moved the green box contents onto the shelf.'], [0,1]),
('tracking', 'Ira gave her notebook to Kavi, who lent it to Luz. Luz returned it to Kavi, while Ira went home. {p}', 'Who currently holds the notebook?', 'Who has physical possession of the notebook at the end?', ['Kavi','Ira','Luz','Nobody'], ['Kavi kept it.','Kavi handed it back to Ira.'], [0,1]),
('tracking', 'The blue folder started on the desk, the yellow folder on the shelf. Mina swapped their positions. She moved the folder now on the shelf into a cabinet. {p}', 'Where is the yellow folder at the end?', 'Identify the final location of the yellow folder.', ['Desk','Cabinet','Shelf','Drawer'], ['She left the desk untouched afterward.','She then moved the folder on the desk into the cabinet.'], [0,1]),
('tracking', 'A meeting was scheduled for the hall. The hall became unavailable, so the meeting moved to the garden. Rain then forced it to the library. The original hall reopened. {p}', 'Where is the meeting finally scheduled?', 'What is the current meeting venue?', ['Library','Hall','Garden','Office'], ['The organizers kept the library booking.','The organizers explicitly moved the meeting back to the hall.'], [0,1]),
('tracking', 'Rin placed a letter in a folder. Sol took the folder to the office. At the office Sol removed the letter and placed it in a tray, then carried the empty folder to the archive. {p}', 'Where is the letter now?', 'Locate the letter, rather than its original folder.', ['Office tray','Archive','Original folder','Reception'], ['No one moved the letter again.','A clerk then moved the letter from the tray to the archive.'], [0,1]),
('tracking', 'A red token and a green token start in separate bags, red in bag X and green in bag Y. Uma swaps the tokens, then removes the token in bag X and places it on a table. {p}', 'Where is the red token now?', 'What is the final location of the red token?', ['Bag Y','Table','Bag X','No location specified'], ['Bag Y is left unchanged.','Uma then removes the token in bag Y and puts it on the table.'], [0,1]),
('reading', 'The workshop requires either a certificate or a supervisor recommendation. A certificate alone is enough only if current. A recommendation alone is enough. Kai has an expired certificate. {p}', 'Does Kai meet the stated requirement?', 'Is Kai eligible on the evidence given?', ['Eligible','Not eligible','Eligible only with a current certificate even if recommended','Cannot decide despite the stated facts'], ['Kai has a supervisor recommendation.','Kai has no supervisor recommendation.'], [0,1]),
('reading', 'All items in the sealed cabinet are catalogued. No item in the display cabinet is catalogued. Items in either cabinet cannot be in both at once. {p}', 'Which statement must be true about the silver bowl?', 'What follows necessarily from the passage?', ['It is catalogued','It is not catalogued','It is in both cabinets','It is in neither cabinet'], ['The silver bowl is in the sealed cabinet.','The silver bowl is in the display cabinet.'], [0,1]),
('reading', 'The notice says the morning class is cancelled but the afternoon class is unchanged unless an email announces a change. The notice is the latest notice. {p}', 'What is the status of the afternoon class?', 'What should a student infer about the afternoon class?', ['It remains scheduled','It is cancelled','It moves to the morning','It is necessarily online'], ['No email announces a change.','A later email explicitly cancels the afternoon class.'], [0,1]),
('reading', 'In a story, Mara is older than Niko, and Niko is older than Oren. The story says Pavi is {p}.', 'Who is the oldest among these four people?', 'Which person is older than every other listed person?', ['Mara','Pavi','Niko','Oren'], ['younger than Oren','older than Mara'], [0,1]),
('reading', 'The guide says the west entrance is for deliveries only and the east entrance is for visitors. During maintenance, visitors use the north entrance instead. The west entrance rule remains unchanged. {p}', 'Which entrance should a visitor use?', 'Where should an ordinary visitor enter?', ['East entrance','North entrance','West entrance','South entrance'], ['Maintenance is not taking place.','Maintenance is taking place.'], [0,1]),
('reading', 'The report states that the sculpture arrived before the painting. The vase arrived after the painting. The clock arrived {p}.', 'Which object arrived first?', 'Identify the earliest arrival among the four objects.', ['Sculpture','Clock','Painting','Vase'], ['after the vase','before the sculpture'], [0,1]),
]

def panels():
    out=[]
    for f,(g,context,q0,q1,options,premises,answers) in enumerate(FAMILIES):
        for v in range(2):
            i=len(out); target=answers[v]; opts=[options[target]]+[x for j,x in enumerate(options) if j!=target]
            rng=random.Random(72026100+i); foils=[1,2,3]; rng.shuffle(foils)
            order=foils[:]; order.insert((i%12)%4,0)
            shifted=order[1:]+order[:1]
            text=context.format(p=premises[v])
            out.append({'id':i,'family':f,'variant':v,'group':g,'questions':[text+'\n'+q0,text+'\n'+q1],'options':opts,'orders':[order,shifted]})
    return out

def summary(cases,rows):
    require(len(rows)==VIEWS,'view coverage')
    def summarize(cs):
        sets=[rows[c['id']*4:c['id']*4+4] for c in cs]; flat=[r for s in sets for r in s]
        return {'tasks':len(cs),'views':len(flat),'reference_correct':sum(s[0]['correct'] for s in sets),'correct_views':sum(r['correct'] for r in flat),'all_four_correct':sum(all(r['correct'] for r in s) for s in sets),'all_four_wrong':sum(not any(r['correct'] for r in s) for s in sets),'unstable_tasks':sum(any(r['correct'] for r in s) and not all(r['correct'] for r in s) for s in sets),'ties':sum(r['tie'] for r in flat),'unrestricted_first_token_correct':sum(r['unrestricted_correct'] for r in flat),'mean_correct_margin':sum(r['correct_margin'] for r in flat)/len(flat),'mean_conditional_probability':sum(r['correct_conditional_probability'] for r in flat)/len(flat)}
    weak=[]; stable=[]
    for c in cases:
        rr=rows[c['id']*4:c['id']*4+4]
        record={'id':c['id'],'family':c['family'],'variant':c['variant'],'group':c['group'],'correct_views':sum(r['correct'] for r in rr),'margins':[r['correct_margin'] for r in rr]}
        (stable if record['correct_views']==4 else weak).append(record)
    return {'stage':'7B-development-only','overall':summarize(cases),'groups':{g:summarize([c for c in cases if c['group']==g]) for g in ('rule','tracking','reading')},'families':18,'both_variants_all_correct':sum(all(r['correct'] for r in rows[f*8:f*8+8]) for f in range(18)),'weakness_records':weak,'stable_records':stable,'forward_calls':VIEWS,'chance_expectation':.25}

def selftest():
    import numpy as np
    cs=panels(); require(len(cs)==N and len({q for c in cs for q in c['questions']})==2*N,'case count')
    for f in range(18):
        require(cs[2*f]['options'][0]!=cs[2*f+1]['options'][0],'contrast answer')
    for g in ('rule','tracking','reading'):
        for l in (0,1): require([sum(c['orders'][l].index(0)==i for c in cs if c['group']==g) for i in range(4)]==[3]*4,'position balance')
    rows=[]
    for c in cs:
        for q in range(2):
            for l in range(2):
                sp={'order':c['orders'][l],'legal':[10,11,12,13]}; x=np.zeros(a.VOCAB,dtype='<f4'); x[sp['legal'][sp['order'].index(0)]]=2; rows.append(a.score(x.tobytes(),sp))
    s=summary(cs,rows); require(s['overall']['all_four_correct']==36 and s['both_variants_all_correct']==18,'perfect summary')
    rows[0]['correct']=False; s=summary(cs,rows); require(s['overall']['unstable_tasks']==1 and s['both_variants_all_correct']==17 and len(s['weakness_records'])==1,'weakness summary')
    print('PASS: 36 cases, 18 contrast families, balanced layouts, scoring, instability and family accounting')

def verify(root,plan_anchor,manifest_anchor,tok=None):
    require(sha(root/'manifest.json')==manifest_anchor and load(root/'manifest.json')==a.inventory(root),'manifest mismatch')
    require(not (root/'abort.json').exists(),'aborted')
    plan=load(root/'plan.json'); require(sha(root/'plan.json')==plan_anchor and plan['schema']==SCHEMA and plan['cases']==panels() and plan['parent_plan']==PARENT_PLAN and plan['parent_manifest']==PARENT_MANIFEST and plan['parent_source']==PARENT_SOURCE,'plan mismatch')
    require(load(root/'release.json')=={'plan_sha':plan_anchor,'phrase':ACTION+' '+plan_anchor},'approval mismatch')
    before=load(root/'before.json'); require(before==load(root/'after.json'),'state changed')
    observed={k:{'shape':v['shape'],'sha256':v['sha256']} for k,v in before.items() if k.startswith('parameter/')}
    require(observed==plan['expected_parameters'] and len(observed)==339 and set(before)-set(observed)=={'buffer/model.rotary_emb.inv_freq'},'checkpoint state mismatch')
    specs=plan['specs']; require(len(specs)==VIEWS,'spec count')
    if tok is not None: require(specs==a.compile_specs(tok,plan['cases']),'token replay mismatch')
    rows=[]
    for i,sp in enumerate(specs):
        c=plan['cases'][i//4]; q=(i%4)//2; l=i%2
        require((sp['case'],sp['question'],sp['layout'],sp['order'])==(c['id'],q,l,c['orders'][l]),'spec mapping')
        require(1<=len(sp['ids'])<=256 and len(sp['legal'])==len(set(sp['legal']))==4 and all(type(t) is int and 0<=t<a.VOCAB for t in sp['ids']+sp['legal']),'spec IDs')
        rec=a.score((root/f'view-{i:03d}.f32').read_bytes(),sp); require(a.close(rec,load(root/f'view-{i:03d}.json')),'score replay'); rows.append(rec)
    s=summary(plan['cases'],rows); require(a.close(s,load(root/'summary.json')),'summary replay')
    status=load(root/'status.json'); require(status['status']=='complete' and status['calls']==VIEWS and 0<=status['peak_reserved']<=6*2**30,'completion')
    expected={'plan.json','release.json','before.json','after.json','summary.json','status.json'}|{f'view-{i:03d}.{ext}' for i in range(VIEWS) for ext in ('json','f32')}
    require(set(a.inventory(root))==expected and sum(p.stat().st_size for p in root.iterdir() if p.is_file())<=MAX_BYTES,'evidence coverage or size')
    return s

def run():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    from stage5 import settings
    from selfedit.comparison import protocol as p
    from selfedit.native import canary
    versions=settings(); require(not OUT.exists(),'previous evidence exists; preserve')
    require(sha(ROOT/'stage7a.py')==PARENT_SOURCE,'parent source')
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',a.BASE,head],check=True)
    subprocess.run(['git','-C',str(ROOT),'diff','--quiet','HEAD','--'],check=True)
    parent=DEV/'evidence'/'SELF-EDIT-Stage7A-behavior24-v1'; a.verify(parent,PARENT_PLAN,PARENT_MANIFEST); prev=load(parent/'plan.json')
    require(prev['source_sha']==PARENT_SOURCE,'parent source anchor')
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    require(hashes==prev['checkpoint_hashes'] and expected==prev['expected_parameters'] and versions==prev['packages'],'parent environment/checkpoint')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch,psutil,numpy as np
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    cases=panels(); specs=a.compile_specs(tok,cases)
    def admission():
        require(torch.cuda.is_available(),'CUDA unavailable'); torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4060 Laptop GPU' and torch.cuda.is_bf16_supported(including_emulation=False),'GPU admission')
        ram=psutil.virtual_memory().available/2**30; free=torch.cuda.mem_get_info(0)[0]/2**30
        print(f'Admission RAM {ram:.3f} GiB; VRAM {free:.3f} GiB',flush=True); require(ram>=3.5 and free>=5,'insufficient headroom')
    admission()
    plan={'schema':SCHEMA,'base':head,'source_sha':sha(Path(__file__)),'parent_plan':PARENT_PLAN,'parent_manifest':PARENT_MANIFEST,'parent_source':PARENT_SOURCE,'revision':p.REVISION,'checkpoint_hashes':hashes,'expected_parameters':expected,'packages':versions,'cases':cases,'specs':specs,'scope':'read-only development; no edits','max_calls':VIEWS}
    key=a.digest(plan); print('Plan SHA-256:',key,flush=True); print(ACTION+' '+key,flush=True)
    phrase=input('Paste ENTIRE approval line > ').strip(); require(phrase==ACTION+' '+key,'exact approval required; no model loaded')
    admission(); OUT.mkdir(); save(OUT/'plan.json',plan); save(OUT/'release.json',{'plan_sha':key,'phrase':phrase}); started=time.perf_counter(); rows=[]
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        require(type(model).__name__=='Qwen2ForCausalLM' and not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),'load integrity'); require(all(getattr(model.config,k)==v for k,v in p.CONFIG.items()),'architecture'); model.eval().requires_grad_(False)
        before=canary._state(model); p.state_check(before,expected); save(OUT/'before.json',before)
        for i,sp in enumerate(specs):
            with torch.inference_mode():
                x=torch.tensor([sp['ids']],dtype=torch.long,device='cuda:0'); output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1,return_dict=True,output_hidden_states=False,output_attentions=False)
                require(tuple(output.logits.shape)==(1,1,a.VOCAB),'logit shape'); raw=output.logits[0,-1].float().cpu().numpy().astype('<f4',copy=False).tobytes()
            torch.cuda.synchronize(0); require(torch.cuda.max_memory_reserved(0)<=6*2**30,'VRAM bound'); rec=a.score(raw,sp)
            with (OUT/f'view-{i:03d}.f32').open('xb') as f: f.write(raw)
            save(OUT/f'view-{i:03d}.json',rec); rows.append(rec)
            if i%4==3: print(f'Completed task {i//4+1}/{N}; forward calls {i+1}',flush=True)
        after=canary._state(model); require(before==after,'registered state changed'); save(OUT/'after.json',after)
        require(sha(Path(__file__))==plan['source_sha'] and sha(ROOT/'stage7a.py')==PARENT_SOURCE,'source changed')
        totals=summary(cases,rows); save(OUT/'summary.json',totals); save(OUT/'status.json',{'status':'complete','calls':VIEWS,'seconds':time.perf_counter()-started,'peak_reserved':torch.cuda.max_memory_reserved(0)})
        save(OUT/'manifest.json',a.inventory(OUT)); anchor=sha(OUT/'manifest.json'); verify(OUT,key,anchor,tok)
        print(json.dumps(totals,indent=2)); print('STAGE7B COMPLETE'); print('Plan SHA-256:',key); print('Manifest SHA-256:',anchor)
    except BaseException as e:
        save(OUT/'abort.json',{'error':type(e).__name__,'message':str(e)[:1500],'completed_views':len(rows)}); raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['selftest','run','verify']); cli.add_argument('evidence',nargs='?',type=Path); cli.add_argument('plan',nargs='?'); cli.add_argument('manifest',nargs='?'); args=cli.parse_args()
    if args.mode=='selftest': selftest()
    elif args.mode=='run': run()
    else: print(json.dumps(verify(args.evidence,args.plan,args.manifest),indent=2))
