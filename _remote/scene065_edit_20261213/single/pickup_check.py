"""Verify actual RGB differences made by the optional a20 appearance repair."""
from pathlib import Path
from pickup_soft import sha, read, save, pixels, MODEL
import argparse
from PIL import Image
import numpy as np


def audit(root):
    source = root/'pickup_soft/complete.json'
    repair = read(source)
    old = root/'preserve/a9_speed/199/complete.json'
    native = root/'native/a9_speed/front/complete.json'
    assert repair['native']==sha(native) and repair['prior']==sha(old) and repair['checkpoint']==MODEL
    assert not repair['probe'] and repair['code']==sha(Path(__file__).with_name('pickup_soft.py'))
    assert repair['method']=='pickup_soft' and repair['case']=='a9_speed'
    assert repair['camera']=='front' and repair['raw']==list(range(199))
    before = after = total = outside = changed_total = 0
    rows=[]
    for i,(u,v,n) in enumerate(zip(repair['rows'], read(old)['rows'], read(native)['rows'])):
        assert u['raw']==v['raw']==n['raw']==i
        assert sha(v['mask_path'])==v['mask_sha256']
        with Image.open(v['mask_path']) as im:
            roi=np.asarray(im)
        owner=pixels(native.parent/f'raw{i:03d}/owner.png',n['files']['owner.png'],True)
        original=pixels(native.parent/f'raw{i:03d}/base_owner.png',n['files']['base_owner.png'],True)
        a=pixels(v['path'],v['sha256'])
        b=pixels(u['path'],u['sha256'])
        changed=(a!=b).any(axis=2)
        assert changed.sum()==u['changed'] and not (changed&~np.isin(owner,[0,21])).any()
        assert not (changed&~np.isin(original,[0,10,21])).any()
        outside+=int((changed&(roi==0)).sum())
        changed_total+=int(changed.sum())
        if i==119:assert not changed[275:332,221:267].any()
        if i>0:
            sample=last|changed
            def diff(x,y):
                return int(np.abs(x[sample].astype('i2')-y[sample]).sum())
            k=diff(a,old_a)
            p=diff(b,old_b)
            total+=int(sample.sum())
            before+=k
            after+=p
            if sample.any():
                rows.append([i,int(sample.sum()),k,p])
        last,old_a,old_b=changed,a,b
    assert i==198 and changed_total==repair['summary']['changed']
    result=dict(sha256=sha(source),total=total,changed=changed_total,outside_initial_blend=outside,
                other_dynamic_actors_changed=0, current_a9_changed=0,
                before=before/(3*total),after=after/(3*total),
                pair_columns=['raw','union_changed_pixels','before_L1','after_L1'],pairs=rows)
    save(root/'metrics/pickup_verified.json',result)
    print({k:v for k,v in result.items() if k!='pairs'})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root.resolve())
