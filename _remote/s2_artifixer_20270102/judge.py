"""Independent CPU scoring on observed cross-time rays only. Labels stay out of the adapter."""
import os,sys,io,argparse,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage import H,E,M,save,sha,room
S=M/'_wsjob/s1_geometry_20261231/editgeo/support'
def read(p):return json.loads(p.read_bytes())
def checked(p,h):
    assert sha(p)==h,p
    return np.load(p,allow_pickle=False)
def evaluate(rgb,proposal,out,mask,ref):
    assert out.shape==proposal.shape==rgb.shape==(5,320,480,3)
    assert out.dtype==proposal.dtype==rgb.dtype==np.uint8
    if not np.array_equal(out[~mask],rgb[~mask]):raise ValueError('Protected pixels changed')
    if not np.array_equal(out[mask],proposal[mask]):raise ValueError('Invalid write-back')
    before=[];after=[];active=[]
    for i,row in enumerate(ref):
        with checked(S/row['file'],row['sha256']) as sensor:
            ids=sensor['reveal'];target=sensor['ref_rgb'].astype('i2')
            active.append(mask[i].reshape(-1)[ids])
            for v,errors in [(rgb,before),(out,after)]:
                errors.append(np.abs(v[i].reshape(-1,3)[ids].astype('i2')-target).sum(-1))
    b,a,m=map(np.concatenate,(before,after,active))
    def metric(k):
        return dict(n=int(k.sum()),before=float(b[k].mean()/3) if k.any() else None,
                    after=float(a[k].mean()/3) if k.any() else None,
                    improved=int((a[k]<b[k]).sum()),worse=int((a[k]>b[k]).sum()))
    return dict(all_reference=metric(np.ones_like(m)),in_mask=metric(m),large_error=metric(m&(b>=60)),
                already_accurate=metric(m&(b<=15)),mask_pixels=int(mask.sum()),
                proposal_outside_mae=float(np.abs(proposal[~mask].astype('i2')-rgb[~mask]).mean()),
                changed=int(np.any(rgb!=out,-1).sum()),protected_changes=0)
def main(score):
    assert __debug__ and room()>12_000_000_000 and not Path('/dev/nvidia0').exists()
    assert sha(S/'manifest.json')=='194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'
    assert sha(E/'inputs.json')==read(H/'checks.json')['sha256']
    labels={(r['actor'],r['camera'],r['raw']):r for r in read(S/'manifest.json')['rows']}
    rows={}
    for actor,info in read(E/'inputs.json').items():
        refs=[labels[actor,info['camera'],f['raw']] for f in info['targets']]
        for base,item in info['bases'].items():
            folder=E/'input'/actor/base
            rgb,mask=[checked(folder/(k+'.npy'),item['hashes'][k]) for k in ('rendered','write_mask')]
            if score is None:
                result=evaluate(rgb,rgb,rgb,mask,refs)
                damaged=rgb.copy();damaged[~mask]^=1
                try:evaluate(rgb,rgb,damaged,mask,refs)
                except ValueError:pass
                else:raise AssertionError('Did not reject invalid composite')
                p=255-rgb
                inverted=evaluate(rgb,p,np.where(mask[...,None],p,rgb),mask,refs)
                assert inverted['changed']==result['mask_pixels']
            else:
                if score=='anchors' and not info['refs']:continue
                dest=E/'results'/base/actor/score
                meta=read(dest/'result.json')
                assert meta['inputs']==sha(E/'inputs.json') and meta['pipeline']==sha(H/'pipeline.json')
                assert meta['actor']==actor and meta['base']==base and meta['refs']==(score=='anchors')
                cand,out=[checked(dest/k,meta['files'][k]) for k in ['candidate.npy','composite.npy']]
                result=evaluate(rgb,cand,out,mask,refs)
                assert result['changed']==meta['changed']
            rows[actor+'/'+base]=result
            print(actor,base,result['in_mask']['n'],result['large_error']['n'])
    save(H/'coverage.json' if score is None else E/'results'/(score+'.json'),
         dict(identity_test=score is None,run=score,rows=rows))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--score',choices=['unpaired','anchors'])
    main(a.parse_args().score)
