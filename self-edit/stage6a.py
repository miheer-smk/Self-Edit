"""Stage 6A: 48 synthetic development panels, read-only Qwen inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from stage5 import check_source, settings, DEV
from selfedit.diagnostic import design as d, measure as m, review
from selfedit.development.instrument import Instrument
from selfedit.development.run import state
from selfedit.native import canary
from selfedit.r1.evidence import digest, publish, read_bound, inventory, encode
from selfedit.r1.records import normalized


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('archive',type=Path); parser.add_argument('sha'); args=parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    check_source(args.archive,args.sha); versions=settings()
    previous=DEV/'evidence'/'SELF-EDIT-Stage5-development24-v1'
    read_bound(previous/'approved.json',d.PRIOR['plan']); read_bound(previous/'manifest.json',d.PRIOR['manifest'])
    out=DEV/'evidence'/'SELF-EDIT-Stage6A-readonly48-v1'
    if out.exists(): raise FileExistsError('prior Stage 6A attempt exists; preserve it')
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct'/'snapshots'/canary.REVISION
    canary._checkpoint(snapshot)  # same pinned files, no model construction or edit
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    plan=d.freeze(args.sha); specs=[m.compile_case(tok,c) for c in plan['cases']]; key=digest(plan)
    import torch
    import psutil
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable before approval')
    torch.cuda.set_device(0)
    if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4060 Laptop GPU' or not torch.cuda.is_bf16_supported(including_emulation=False): raise RuntimeError('unexpected GPU before approval')
    ram=psutil.virtual_memory().available/1024**3; vram=torch.cuda.mem_get_info(0)[0]/1024**3
    print(f'Admission RAM {ram:.3f} GiB, VRAM {vram:.3f} GiB',flush=True)
    if ram<3.5 or vram<4: raise RuntimeError('close unused applications before approval; no run reserved')
    print('Offline admission PASS: 48 synthetic panels, 288 views; zero weights modified.',flush=True)
    print('Plan SHA-256:',key,flush=True)
    print('Development only; maximum 432 forward calls, 80 MB evidence; no repair or weight writes.',flush=True)
    print('Retain the plan digest. If you approve this read-only run enter exactly:',flush=True)
    print(d.ACTION+' '+key,flush=True)
    phrase=input('> ').strip()
    if phrase!=d.ACTION+' '+key: raise PermissionError('exact approval required; no model loaded')
    out.mkdir(parents=True,exist_ok=False)
    publish(out/'plan.json',plan); publish(out/'release.json',{'plan_sha':key,'phrase':phrase,'scope':'read-only development'})
    started=time.perf_counter(); rows=[]; engine=None; phase='startup'
    try:
        import torch
        import numpy as np
        import psutil
        random.seed(11); np.random.seed(12); torch.manual_seed(11)
        torch.cuda.set_device(0)
        if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4060 Laptop GPU' or not torch.cuda.is_bf16_supported(including_emulation=False): raise RuntimeError('unexpected GPU')
        if psutil.virtual_memory().available<3.5*1024**3 or torch.cuda.mem_get_info(0)[0]<4*1024**3: raise RuntimeError('insufficient RAM or VRAM headroom')
        torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model=canary._load(snapshot); engine=Instrument(model,tok,torch)
        baseline=state(model); publish(out/'before.json',baseline)
        publish(out/'runtime.json',{'packages':versions,'gpu':torch.cuda.get_device_name(0),'eos':engine.eos,'tokenizer_size':len(tok),'deterministic':True,'source':args.sha,'revision':canary.REVISION,'seed_torch':11,'seed_numpy':12})
        phase='measurement'
        for c,inputs in zip(plan['cases'],specs,strict=True):
            if engine.calls+9>d.POLICY['max_calls']: raise RuntimeError('call budget')
            folder=out/f"panel-{c['id']:02d}"; folder.mkdir(); publish(folder/'inputs.json',inputs)
            scores={}; calls=tokens=0
            for view in d.VIEWS:
                rec,raw=m.observe(engine,inputs[view],view)
                m.validate_record(inputs[view],view,rec,raw,engine.eos,tok)
                publish(folder/f'{view}.json',rec)
                if view in d.POLICY['full_first_vectors']:
                    with (folder/f'{view}.f32').open('xb') as f: f.write(raw)
                scores[view]=m.score(c,view,rec); calls+=len(rec['steps']); tokens+=sum(s['length'] for s in rec['steps'])
            row={'id':c['id'],'group':c['group'],'scores':scores,'calls':calls,'tokens':tokens}; publish(folder/'result.json',row); rows.append(row)
            if torch.cuda.max_memory_reserved(0)>6*1024**3: raise RuntimeError('VRAM threshold')
            print(f"Completed panel {c['id']+1}/48; calls {engine.calls}",flush=True)
        phase='reconstruction'
        publish(out/'after.json',state(model,baseline)); totals=m.summary(rows)
        if totals['forward_calls']!=engine.calls or totals['processed_tokens']!=engine.processed: raise ValueError('resource accounting')
        publish(out/'summary.json',totals); review.reconstruct(out,plan,tok); check_source(args.archive,args.sha)
        status={'status':'complete','cases':48,'calls':engine.calls,'seconds':time.perf_counter()-started,'peak_allocated':torch.cuda.max_memory_allocated(0),'peak_reserved':torch.cuda.max_memory_reserved(0)}
        publish(out/'status.json',status)
        manifest={'schema':plan['schema'],'status':'complete','entries':inventory(out)['entries']}
        size=sum(x.get('bytes',0) for x in manifest['entries'])+len(encode(manifest))
        if size>d.POLICY['max_bytes']: raise RuntimeError('evidence size cap')
        anchor=publish(out/'manifest.json',manifest); review.verify(out,anchor,key)
        print('STAGE6A COMPLETE',flush=True); print('Plan SHA-256:',key,flush=True); print('Manifest SHA-256:',anchor,flush=True)
        print('Evidence bytes:',size,flush=True); print(json.dumps(totals,indent=2),flush=True); print(json.dumps(status,indent=2),flush=True)
    except BaseException as exc:
        # Never overwrite a partial attempt or existing completion artifacts.
        publish(out/'abort.json',{'phase':phase,'completed':len(rows),'calls':engine.calls if engine else 0,'error':type(exc).__name__,'reason':str(exc)[:1500]})
        raise

if __name__=='__main__': main()
