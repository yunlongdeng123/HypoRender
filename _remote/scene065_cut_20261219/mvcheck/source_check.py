"""Verify whether a17 layer edits entered any adjacent-camera overlap."""
from check import M,J,Checks,FR,SIDE,load,read,save,sha,match,weight
import numpy as np
import argparse

def inspect(folder):
    root=J/'fullq'/folder
    assert root.parent==J/'fullq' and root.resolve()==root
    summary=read(root/'summary.json')
    assert summary['actor']=='a17' and summary['source']=='work/diff115/L1'
    rows=[]
    for f in summary['outputs']:
        i=f['raw']
        path=root/'completed'/f'raw{i:03}/front.png'
        assert str(path)==f['path']
        ext={FR:dict(path=str(path.relative_to(J)),raw=i,sha256=f['sha256'],input_sha256=f['source_sha256'])}
        meta,state=load('diff115',i,ext)
        vs=meta['views']
        v=vs[FR]
        with np.load(J/f'fullq/masks/raw{i:03}/front.npz',allow_pickle=False) as m:
            mask=m['owner']
            assert sha(mask.tobytes())==v['owner_sha256']
        delta=(v['image']!=v['base']).any(2)
        assert int(delta.sum())==f['changed_px']
        side={}
        for k in SIDE:
            support=weight(v,vs[k])>0
            fa,fb,labels=match(v,vs[k],k==SIDE[1])
            side[k]=dict(shared_sector_px=int(support.sum()),changed_shared_px=int((support&delta).sum()),
                         matched_patches=len(labels),changed_matched_patches=int(delta[fa].any(1).sum()),
                         a17_owner_px=vs[k]['owner_px']['a17'])
        rows.append(dict(raw=i,accepted=f['applied'],changed_px=int(delta.sum()),
            non_a17_px=int((delta&(mask!=18)).sum()),pairs=side))
    return dict(variant=folder,receipt=sha((root/'summary.json').read_bytes()),rows=rows,
                source_code=sha((M/'check.py').read_bytes()),script=sha((M/'source_check.py').read_bytes()),
                stage='source_before_ReCam',policy_replayed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant')
    v=p.parse_args().variant
    report=inspect(v)
    print(report)
    save(M/('source_'+v+'.json'),report)
