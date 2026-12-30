"""Rigid low-speed control. Fixed optical offsets, no RGB fitting, unmodified scores."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cross_view import *
from PIL import Image
FACTORS=[0,1,-1,.5]
def run():
    scene,src=sources()
    test=e.read(HERE/'ray_test.json')
    assert e.sha(Q/'ray_inputs.npz')==test['sources']['ray_inputs.npz']
    with np.load(Q/'ray_inputs.npz') as f:
        inp,records=f['inputs'],f['records']
    out=[]
    for j in range(0,len(records),2):
        im=[];meta=[]
        keep=True
        for h in (j,j+1):
            _,_,_,l,u,_=records[h]
            p=inp[int(l):int(u),3:5]
            margin=np.minimum(p,[959,639]-p)-np.abs(test['rows'][h]['mean_offset'])
            keep=keep&(margin>9).all(1)
        for h in (j,j+1):
            raw,t,c,l,u,v=records[h]
            r=test['rows'][h];i=int(raw);k=int(c-1)
            assert r['cam']==k and r['raw']==i and r['n']==u-l and r['actor']==f'a{int(t-1)}'
            key=(i,e.CAMS[k])
            ims=frame(scene,src,key)
            offset=np.array(r['mean_offset'])
            pts=inp[int(l):int(u),3:5]
            pts=pts[keep]
            assert len(pts)>=30 and (pts-abs(offset)>9).all() and (pts+abs(offset)<[950,630]).all()
            # On a rectified photo a global-shutter prediction should be read at
            # photo position minus the rolling-minus-centre optical displacement.
            target=cv2.remap(ims['real'].astype('f'),pts[None].astype('f'),None,cv2.INTER_LINEAR)
            patches={};mae={}
            for tag,image in ims.items():
                img=a.gray(image[:,:,::-1])
                patches[tag]=[]
                mae[tag]=[]
                for beta in FACTORS:
                    p=(pts-beta*offset).astype('f')
                    patches[tag].append(a.patches(img,p))
                    z=cv2.remap(image.astype('f'),p[None],None,cv2.INTER_LINEAR)
                    mae[tag].append(float(np.abs(z-target).mean(dtype='d')))
            im.append(patches);meta.append(mae)
        match={tag:[calc(l,r) for l,r in zip(im[0][tag],im[1][tag])] for tag in labels}
        out.append(dict(actor=r['actor'],raw=i,mae=meta,match=match,n=len(pts)))
        if j%50==0:print(i,len(out),flush=True)
    assert len(out)==116
    path=Q/'optical_details.json';path.write_text(json.dumps(out,allow_nan=False))
    summary={}
    for name in ('a3','a7'):
        group=[r for r in out if r['actor']==name]
        for tag in labels:
            z=np.array([[m[tag] for m in r['mae']] for r in group])
            matches=[[r['match'][tag][k] for r in group] for k in range(len(FACTORS))]
            summary.setdefault(name,{})[tag]=dict(n=len(group),front=z[:,0].mean(0).tolist(),right=z[:,1].mean(0).tolist(),
                both=z.mean((0,1)).tolist(),better_than_original=(z.mean(1)<z.mean(1)[:,:1]).sum(0).tolist(),
                ok=[sum(m['ok'] for m in row) for row in matches],le2=[sum(m['ok'] and m['px']<=2 for m in row) for row in matches])
        print(name,summary[name]['I10'])
    d=dict(fractions=FACTORS,groups=summary,source=e.sha(Path(__file__)),inputs=e.sha(HERE/'ray_test.json'),rows=e.sha(path),
      convention='Sample frozen predictions on camera projection rays at fixed per-view optical offset. Offset from rig motion, no RGB fit. RGB MAE vs unchanged GT, directions averaged within a pair, observations equally weighted. Matching uses native 960 grid, not historical 832. No corrected scores or corrected frames released.')
    (HERE/'readout_control.json').write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run()
