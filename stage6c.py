"""Owner-run fresh numerical interface comparison, Qwen 1.5B, zero edits."""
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
from selfedit.interface import design as d, measure as m, review as r
from selfedit.comparison import protocol as p
from selfedit.native import canary
from selfedit.r1.evidence import digest,publish,inventory,encode


def main():
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('archive',type=Path); cli.add_argument('sha'); args=cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    check_source(args.archive,args.sha); versions=settings()
    out=DEV/'evidence'/'SELF-EDIT-Stage6C-interface24-v1'
    if out.exists(): raise FileExistsError('prior Stage 6C attempt exists; preserve it')
    parent,old_env=r.parent_check(DEV/'evidence'/'SELF-EDIT-Stage6B-matched48-v1')
    snapshot=DEV/'cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct'/'snapshots'/p.REVISION
    hashes,expected=p.checkpoint(snapshot,DEV/'logs/Stage6B-checkpoint/checkpoint_manifest.json')
    if hashes!=parent['checkpoint_hashes'] or expected!=parent['expected_parameters']: raise ValueError('parent checkpoint mismatch')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_fast=True)
    if len(tok)!=old_env['tokenizer_size'] or versions!=old_env['packages']: raise ValueError('parent environment differs')
    specs=[d.compile_case(tok,c) for c in d.panels()]
    plan=r.freeze(args.sha,hashes,expected,specs); key=digest(plan)
    import torch,numpy as np,psutil
    def admission():
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.cuda.set_device(0)
        if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4060 Laptop GPU' or not torch.cuda.is_bf16_supported(including_emulation=False): raise RuntimeError('unexpected GPU')
        ram=psutil.virtual_memory().available/1024**3; vram=torch.cuda.mem_get_info(0)[0]/1024**3
        print(f'Admission RAM {ram:.3f} GiB, VRAM {vram:.3f} GiB',flush=True)
        if ram<3.5 or vram<5: raise RuntimeError('insufficient headroom')
    admission()
    print('PASS: pinned checkpoint, prior evidence and 288 fresh rendered/tokenized inputs; no model loaded.',flush=True)
    print('24 panels, 12 additive-conflict, five methods, no model edits. Max calls:',d.MAX_CALLS,flush=True)
    print('Plan SHA-256:',key,flush=True)
    print('Retain digest externally. Only if authorized, paste the ENTIRE following line (including digest):',flush=True)
    print(d.ACTION+' '+key,flush=True)
    phrase=input('> ').strip()
    if phrase!=d.ACTION+' '+key: raise PermissionError('exact approval required; no model loaded')
    admission(); out.mkdir(parents=True,exist_ok=False)
    publish(out/'plan.json',plan); publish(out/'release.json',{'plan_sha':key,'phrase':phrase,'scope':'read-only reasoning interface'})
    started=time.perf_counter(); rows=[]; engine=None; phase='startup'
    try:
        random.seed(11); np.random.seed(12); torch.manual_seed(11)
        torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.75,device=0); torch.cuda.reset_peak_memory_stats(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager')
        if type(model).__name__!='Qwen2ForCausalLM' or any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')): raise ValueError('unexpected load')
        if any(getattr(model.config,k)!=v for k,v in p.CONFIG.items()): raise ValueError('runtime architecture')
        model.eval().requires_grad_(False)
        if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight: raise ValueError('tied weights differ')
        baseline=canary._state(model); p.state_check(baseline,expected); publish(out/'before.json',baseline)
        engine=m.Engine(model,tok,torch)
        if engine.eos!=old_env['eos']: raise ValueError('stop tokens differ')
        publish(out/'runtime.json',{'packages':versions,'gpu':torch.cuda.get_device_name(0),'eos':engine.eos,'tokenizer_size':len(tok),'deterministic':True,'source':args.sha,'revision':p.REVISION,'seed_torch':11,'seed_numpy':12})
        phase='measurement'
        for c,sp in zip(plan['cases'],specs,strict=True):
            if engine.calls+11+d.MAX_GENERATION>d.MAX_CALLS: raise RuntimeError('call budget')
            folder=out/f'panel-{c["id"]:02d}'; folder.mkdir(); publish(folder/'inputs.json',sp)
            records={}
            for name,s in sp.items():
                rec,raw=m.observe(engine,s,name); m.check_record(s,name,rec,raw,engine.eos,tok); publish(folder/f'{name}.json',rec)
                if raw is not None:
                    with (folder/f'{name}.f32').open('xb') as f: f.write(raw)
                records[name]=rec
            row=m.score(c,sp,records); publish(folder/'result.json',row); rows.append(row)
            print(f'Completed panel {c["id"]+1}/24; calls {engine.calls}; reasoning stop {row["reason_stop"]}',flush=True)
        phase='reconstruction'
        after=canary._state(model)
        if after!=baseline: raise ValueError('registered state changed')
        publish(out/'after.json',after)
        totals=m.summarize(rows)
        if totals['forward_calls']!=engine.calls or totals['processed_tokens']!=engine.processed: raise ValueError('resource accounting')
        publish(out/'summary.json',totals); r.reconstruct(out,plan,tok); check_source(args.archive,args.sha)
        status={'status':'complete','cases':d.N,'calls':engine.calls,'seconds':time.perf_counter()-started,'peak_allocated':torch.cuda.max_memory_allocated(0),'peak_reserved':torch.cuda.max_memory_reserved(0)}
        publish(out/'status.json',status)
        manifest={'schema':d.SCHEMA,'status':'complete','entries':inventory(out)['entries']}
        size=sum(x.get('bytes',0) for x in manifest['entries'])+len(encode(manifest))
        if size>d.MAX_BYTES: raise RuntimeError('evidence size cap')
        anchor=publish(out/'manifest.json',manifest); r.verify(out,anchor,key)
        print('STAGE6C COMPLETE',flush=True); print('Plan SHA-256:',key,flush=True); print('Manifest SHA-256:',anchor,flush=True); print('Evidence bytes:',size,flush=True)
        print(json.dumps(totals,indent=2),flush=True); print(json.dumps(status,indent=2),flush=True)
    except BaseException as exc:
        publish(out/'abort.json',{'phase':phase,'completed':len(rows),'calls':engine.calls if engine else 0,'error':type(exc).__name__,'reason':str(exc)[:1500]}); raise

if __name__=='__main__': main()
