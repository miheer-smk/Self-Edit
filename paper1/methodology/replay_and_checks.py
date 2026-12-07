"""Read-only Stage18B retrospective replay and synthetic algebra checks.
Usage: python replay_and_checks.py <Stage18B zip> <output json>
Requires NumPy. No model inference. Do not overwrite the input archive.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def replay(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        plan=json.loads(z.read('plan.json'))
        summary=json.loads(z.read('summary.json'))
        groups=defaultdict(dict)
        conditions=('original','ablated','restored')
        for s in plan['specs']:
            j=s['id']; k=(s['group'],s['variant']); l=s['layout']; i=s['order'].index(s['target']); tokens=s['legal']
            assert len(tokens)==2 and len(s['order'])==2 and l not in groups[k]
            m=[]
            for cond in conditions:
                v=np.frombuffer(z.read(f'view-{j:03d}-{cond}.f32'),dtype='<f4').astype(np.float64)
                assert np.isfinite(v).all()
                m.append(float(v[tokens[i]]-v[tokens[1-i]]))
            groups[k][l]=m
        keys=sorted(groups)
        assert len(keys)==48 and all(set(groups[k])=={0,1} for k in keys)
        a=np.array([[groups[k][0],groups[k][1]] for k in keys]); base,edit,restore=a.transpose(2,0,1)
        assert np.array_equal(base,restore)
        assert [int((v>0).sum()) for v in (base,edit,restore)]==[summary['overall']['correct'][c] for c in conditions]
        delta=edit-base; c=delta.mean(axis=1); h=(delta[:,0]-delta[:,1])/2
        assert np.allclose(delta,np.column_stack([c+h,c-h]),atol=0,rtol=0)
        b=base.mean(axis=1)>0; e=edit.mean(axis=1)>0
        return {'archive_sha256':sha(path),'scope':'retrospective development set; ties not correct; labels tied to positions; not semantic ground truth','questions':len(keys),'source_groups':len(set(k[0] for k in keys)),'views':int(base.size),'view_correct':[int((v>0).sum()) for v in (base,edit,restore)],'layout_correct':[[int((base[:,i]>0).sum()),int((edit[:,i]>0).sum())] for i in (0,1)],'opposite_direction_count':int((delta[:,0]*delta[:,1]<0).sum()),'rms_layout_average':float(np.sqrt(np.mean(c*c))),'rms_layout_contrast':float(np.sqrt(np.mean(h*h))),'mean_layout_average':float(c.mean()),'mean_abs_layout_contrast':float(abs(h).mean()),'averaged_margin_correct':[int(b.sum()),int(e.sum())],'averaged_margin_gains':int((~b&e).sum()),'averaged_margin_losses':int((b&~e).sum()),'exact_margin_restoration':True,'rows':[{'group':k[0],'variant':k[1],'base_margins':base[i].tolist(),'edited_margins':edit[i].tolist(),'average_delta':float(c[i]),'half_layout_contrast':float(h[i])} for i,k in enumerate(keys)]}

def synthetic():
    rng=np.random.default_rng(4407); K=4; Q=256
    content=rng.normal(size=(Q,K)); label=rng.normal(size=(Q,K)); position=rng.normal(size=(Q,K))
    center=lambda a:a-a.mean(axis=-1,keepdims=True)
    # content index c is mapped to a position and independently rotated label.
    c=np.arange(K); p=np.array([(c+i)%K for i in range(K)])
    l=np.array([[(p[i]+j)%K for j in range(K)] for i in range(K)])
    pos=np.broadcast_to(p[:,None,:],l.shape)
    for k in range(K):
        assert len(set(zip(pos[:,:,k].ravel(),l[:,:,k].ravel())))==K*K
    def tensor(s,b,h): return center(s[:,None,None,:]+b[:,l]+h[:,pos])
    x=tensor(content,label,position); recovered=x.mean(axis=(1,2)); expected=center(content)
    err=float(np.max(abs(recovered-expected))); assert err<1e-12
    nuisance=tensor(np.zeros_like(content),label,position)
    nuisance_error=float(np.max(abs(nuisance.mean(axis=(1,2))))); assert nuisance_error<1e-12
    # A content-dependent presentation interaction with nonzero mean is not identifiable as a distinct component.
    hidden=rng.normal(size=(Q,K)); interaction=center(hidden[:,None,None,:]*(1+(l==0)[None,:,:,:]))
    shifted=x+interaction
    alias_error=float(np.max(abs(shifted.mean(axis=(1,2))-expected))); assert alias_error>0.1
    # Equally valid decomposition obtained by moving the interaction mean into the content term.
    mean=interaction.mean(axis=(1,2)); rec=(expected+mean)[:,None,None,:]+(x-expected[:,None,None,:])+(interaction-mean[:,None,None,:]); assert np.allclose(rec,shifted)
    return {'seed':4407,'questions':Q,'balanced_cells':K*K,'max_additive_recovery_error':err,'max_pure_nuisance_mean':nuisance_error,'nonzero_mean_interaction_alias_max_error':alias_error,'observationally_equivalent_decomposition_verified':True,'scope':'synthetic algebra tests only; no empirical method validation'}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('archive',type=Path); ap.add_argument('output',type=Path); args=ap.parse_args(); assert args.archive.resolve()!=args.output.resolve()
    result={'stage':'P1-S4','replay':replay(args.archive),'synthetic':synthetic()}; args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8'); print(json.dumps({'replay':{k:v for k,v in result['replay'].items() if k!='rows'},'synthetic':result['synthetic']},indent=2))
