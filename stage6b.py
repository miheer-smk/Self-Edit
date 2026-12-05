"""Owner-run 1.5B matched Stage 6A comparison; no weight intervention."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from stage5 import check_source, settings, DEV
from selfedit.diagnostic import design as d, measure as m
from selfedit.comparison import protocol as p
from selfedit.development.instrument import Instrument
from selfedit.native import canary
from selfedit.r1.evidence import digest,publish,inventory,encode


def main():
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('archive',type=Path); cli.add_argument('sha'); args=cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    check_source(args.archive,args.sha); versions=settings()
    parent_root=DEV/'evidence'/'SELF-EDIT-Stage6A-readonly48-v1'
    out=DEV/'evidence'/'SELF-EDIT-Stage6B-matched48-v1'
    if out.exists(): raise FileExistsError('prior Stage 6B attempt exists; preserve it')
    parent=p.prior(parent_root); _,specs,old,_,old_env=parent
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    if [m.compile_case(tok,c) for c in d.panels()]!=specs or len(tok)!=old_env['tokenizer_size']: raise ValueError('tokenizer differs from Stage 6A; stop before approval')
    plan=p.freeze(args.sha,hashes,expected,specs); key=digest(plan)
    import torch,numpy as np,psutil
    def admission():
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.cuda.set_device(0)
        if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4060 Laptop GPU' or not torch.cuda.is_bf16_supported(including_emulation=False): raise RuntimeError('unexpected GPU')
        ram=psutil.virtual_memory().available/1024**3; vram=torch.cuda.mem_get_info(0)[0]/1024**3
        print(f'Admission RAM {ram:.3f} GiB, VRAM {vram:.3f} GiB',flush=True)
        if ram<3.5 or vram<5: raise RuntimeError('close unused applications; insufficient headroom')
    admission()
    print('PASS: pinned checkpoint, Stage 6A evidence, 288 identical rendered and tokenized inputs; no model loaded.',flush=True)
    print('Plan SHA-256:',key,flush=True)
    print('Development only; 48 matched panels, <=432 forwards, <=80 MB evidence, zero weight edits.',flush=True)
    print('Retain this plan digest externally. If authorized, enter the exact displayed phrase:',flush=True)
    print(p.ACTION+' '+key,flush=True)
    phrase=input('> ').strip()
    if phrase!=p.ACTION+' '+key: raise PermissionError('exact approval required; no model loaded')
    admission(); out.mkdir(parents=True,exist_ok=False)
    publish(out/'plan.json',plan); publish(out/'release.json',{'plan_sha':key,'phrase':phrase,'scope':'read-only matched development'})
    started=time.perf_counter(); rows=[]; engine=None; phase='startup'
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11)
        torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        if type(model).__name__!='Qwen2ForCausalLM' or any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')): raise ValueError('unexpected checkpoint load')
        if any(getattr(model.config,k)!=v for k,v in p.CONFIG.items()): raise ValueError('runtime architecture')
        model.eval().requires_grad_(False)
        if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight: raise ValueError('tied weights differ')
        baseline=canary._state(model); p.state_check(baseline,expected); publish(out/'before.json',baseline)
        engine=Instrument(model,tok,torch)
        if engine.eos!=old_env['eos']: raise ValueError('stop tokens differ')
        publish(out/'runtime.json',{'packages':versions,'gpu':torch.cuda.get_device_name(0),'eos':engine.eos,'tokenizer_size':len(tok),'deterministic':True,'source':args.sha,'revision':p.REVISION,'seed_torch':11,'seed_numpy':12})
        phase='measurement'
        for c,inputs in zip(plan['cases'],specs,strict=True):
            if engine.calls+9>d.POLICY['max_calls']: raise RuntimeError('call budget')
            if torch.cuda.max_memory_reserved(0)>6*1024**3: raise RuntimeError('VRAM threshold')
            folder=out/f'panel-{c["id"]:02d}'; folder.mkdir(); publish(folder/'inputs.json',inputs)
            scores={}; calls=tokens=0
            for view in d.VIEWS:
                rec,raw=m.observe(engine,inputs[view],view); m.validate_record(inputs[view],view,rec,raw,engine.eos,tok)
                publish(folder/f'{view}.json',rec)
                if view in d.POLICY['full_first_vectors']:
                    with (folder/f'{view}.f32').open('xb') as f: f.write(raw)
                scores[view]=m.score(c,view,rec); calls+=len(rec['steps']); tokens+=sum(s['length'] for s in rec['steps'])
            row={'id':c['id'],'group':c['group'],'scores':scores,'calls':calls,'tokens':tokens}; publish(folder/'result.json',row); rows.append(row)
            if torch.cuda.max_memory_reserved(0)>6*1024**3: raise RuntimeError('VRAM threshold')
            print(f'Completed panel {c["id"]+1}/48; calls {engine.calls}',flush=True)
        phase='reconstruction'
        after=canary._state(model)
        if after!=baseline: raise ValueError('registered state changed')
        publish(out/'after.json',after)
        totals=m.summary(rows); totals['stage']='6B-development-only'; totals['comparison']=p.compare(old,rows)
        if totals['forward_calls']!=engine.calls or totals['processed_tokens']!=engine.processed: raise ValueError('resource accounting')
        publish(out/'summary.json',totals); p.reconstruct(out,plan,parent,tok); check_source(args.archive,args.sha)
        status={'status':'complete','cases':48,'calls':engine.calls,'seconds':time.perf_counter()-started,'peak_allocated':torch.cuda.max_memory_allocated(0),'peak_reserved':torch.cuda.max_memory_reserved(0)}
        publish(out/'status.json',status)
        manifest={'schema':p.SCHEMA,'status':'complete','entries':inventory(out)['entries']}
        size=sum(x.get('bytes',0) for x in manifest['entries'])+len(encode(manifest))
        if size>d.POLICY['max_bytes']: raise RuntimeError('evidence size cap')
        anchor=publish(out/'manifest.json',manifest); p.verify(out,anchor,key,parent_root)
        print('STAGE6B COMPLETE',flush=True); print('Plan SHA-256:',key,flush=True); print('Manifest SHA-256:',anchor,flush=True); print('Evidence bytes:',size,flush=True)
        print(json.dumps(totals,indent=2),flush=True); print(json.dumps(status,indent=2),flush=True)
    except BaseException as exc:
        publish(out/'abort.json',{'phase':phase,'completed':len(rows),'calls':engine.calls if engine else 0,'error':type(exc).__name__,'reason':str(exc)[:1500]}); raise

if __name__=='__main__': main()
