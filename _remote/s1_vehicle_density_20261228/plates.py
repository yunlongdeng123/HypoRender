"""Assemble diagnostic panels on the instance from verified isolated renders."""
import cv2, numpy as np
from launch import B,J,sha,save,read
stats={k:read(B/f'screen_{k}.json') for k in ('A','P05')}
examples=read(B/'quality.json')['examples']
out=[]
for e in examples:
    key=e['key'];images=[]
    for method,s in stats.items():
        assert s['updates']==0 and s['checkpoint']==read(B/'score/records'/f'{method}.json')['checkpoint']
        entry=s['examples'][key];fn=entry['file']
        assert sha(fn)==entry['sha']
        image=cv2.imread(fn,1)
        images.append(image)
    a,b=images
    h,w=a.shape[:2];w//=2
    p=J/'figures'/('isolated_'+key+'.png')
    plate=np.concatenate((a[:,:w],b[:,:w],a[:,w:],b[:,w:]),axis=1)
    if not p.exists():assert cv2.imwrite(str(p),plate)
    assert np.array_equal(cv2.imread(str(p),1),plate)
    out.append(dict(key=key,file=p.name,sha=sha(p),bytes=p.stat().st_size))
save(B/'plates.json',dict(source=sha(__file__),n=len(out),examples=out,
    provenance={k:sha(B/f'screen_{k}.json') for k in stats},order=['A_solo_gray','P05_solo_gray','A_alpha','P05_alpha']))
print(len(out))
