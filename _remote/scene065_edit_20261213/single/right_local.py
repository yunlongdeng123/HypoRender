"""Right-front a7 removal. Same sensor road repair inside a7 and keep RGB outside."""
import argparse
from pathlib import Path
import numpy as np
import cv2
from preserve import load, save, write, sha, read, check, CH, KEEP, smooth, distance, blend


def road_tone(edited,orig,before,after,core,weight):
    # Estimate the low-frequency road colour from this exposure. Exclude
    # vehicle owners and bright paint from the reference strip.
    y,x=np.mgrid[:480,:832]
    edge=int(np.where(core)[1].max())+14
    value=orig.astype('f').mean(2)
    donor=(before==0)&(after==0)&(x>=edge)&(x<edge+70)&(value>58)&(value<146)
    mask=(weight>0)&(after==0)
    if mask.sum()<8 or donor.sum()<40:
        return edited
    # Smooth in y. This is a low-frequency correction, not texture copying.
    den=donor.sum(1).astype('f')
    def blur(z):
        return cv2.GaussianBlur(z,(1,55),sigmaX=0,sigmaY=10,borderType=cv2.BORDER_REPLICATE)
    density=blur(den[:,None])[:,0]
    rgb=blur(np.where(donor[...,None],orig,0).sum(1).astype('f'))/np.maximum(1,density[:,None])
    idx=np.clip(y[mask]+np.rint((edge+30-x[mask])*.18).astype(int),0,479)
    target=rgb[idx]
    confidence=smooth((density[idx]-5.)/18.)[:,None]
    base=edited[mask].astype('f')
    lo=cv2.GaussianBlur(edited.astype('f'),(15,15),4.)[mask]
    texture=np.clip(base-lo,-12,14)
    fill=.86*target+.14*lo+.78*texture
    result=edited.copy()
    result[mask]=np.clip(np.rint(base+confidence*(fill-base)),0,255).astype('uint8')
    return result


def run(root,dest,ids):
    cv2.setNumThreads(1)
    folder=root/'native/a7_delete/front_right'
    markers=dict(native=folder/'complete.json',candidate=root/'right_candidate/complete.json',
                 base_recam=KEEP.parent/'CAM_FRONT_RIGHT/complete.json')
    pins={k:sha(p) for k,p in markers.items()}
    paths={k:read(v) for k,v in markers.items()}
    keep=paths['base_recam']
    src=paths['native']
    candidate=paths['candidate']
    check(candidate['checkpoint']==src['checkpoint']==keep['checkpoint_sha256']==CH,'Wrong weights')
    check(candidate['native_sha256']==pins['native'] and candidate['camera']==src['camera']=='front_right'
          and keep['camera']=='CAM_FRONT_RIGHT' and keep['route']=='keep','Different view')
    check(candidate['anchor_raws']==[98,106,112,126,198] and candidate['donor_camera']=='front_right',
          'Expected a right-front projection')
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    y,x=np.mgrid[0:480,0:832]
    previous=None
    for i in ids:
        n,s,b=[paths[k]['rows'][i] for k in ('native','candidate','base_recam')]
        check(n['raw']==s['raw']==b['raw']==i and b['donor_raw']==i and b['stage']=='recam','Wrong time')
        def field(name,mask=False):
            return load(folder/f'raw{i:03d}'/name,n['files'][name],mask=mask,small=True)
        before,after=field('base_owner.png',True),field('owner.png',True)
        check(not (after==8).any() and n['edit']==dict(actor='a7',remove=True),'Unexpected edit')
        edited=load(s['path'],s['sha256'],small=True)
        orig=load(b['frame_path'],b['frame_sha256'])
        weight=np.zeros_like(before)
        core=before==8
        stable=(before==after)&(before!=0)
        if core.any() and n['changed']:
            scale=np.sqrt(float(core.sum()))
            dist=distance(core)
            # Keep near objects even along the left edge of the sensor.
            width=np.clip(.125*scale,3.,12.)
            alpha=1.-smooth((dist-2.)/width)
            # The truncated owner footprint extends above the visible pickup.
            # Use the same-frame white cab and tailgate to trim that upper overspill.
            ys=np.where(core)[0]
            start,end=np.percentile(ys,[2,98])
            tailgate=(orig.min(2)>166)&(np.ptp(orig,axis=2)<68)&core&(y>start+.28*(end-start))
            first=np.where(tailgate.sum(1)>=3)[0]
            ceiling=min(first[0] if len(first) else 1000, start+.36*(end-start))
            alpha*=smooth((y-ceiling+21.)/14.)
            core=core&(y>=ceiling-6)
            alpha[stable]=0.
            check(float(alpha[:,110:].max())==0.,'Unexpected footprint outside the a7 side of the sensor')
            weight=np.rint(255*alpha).astype('uint8')
        untreated=blend(orig,edited,weight)
        if core.any() and n['changed']:
            edited=road_tone(edited,orig,before,after,core,weight)
        output=blend(orig,edited,weight)
        changed=np.any(output!=orig,axis=2)
        check(not changed[stable|(weight==0)].any(),'Exterior or other vehicle changed')
        check(not changed.any() or bool(n['changed']),'Unchanged frame modified')
        check(np.array_equal(output[core],edited[core]),'Original a7 reintroduced')
        def edge(im):
            # Additional edge contrast in the feather only.
            delta=np.abs(im.astype('f')-orig).mean(2)
            grad=np.abs(np.diff(weight.astype('f')/255,axis=1))
            return float(((delta[:,1:]+delta[:,:-1])*.5*grad).sum())
        path=dest/f'raw{i:03d}.png'
        band=weight>0
        temporal={}
        if previous is not None:
            j,prior,last=previous
            area=band|last
            if i==j+1 and area.any():
                temporal=dict(mae=float(cv2.absdiff(output,prior)[area].mean()),pixels=int(area.sum()))
        previous=i,output,band
        rows.append(dict(raw=i,path=str(path),sha256=save(path,output),core=int(core.sum()),
                         edge_before=edge(untreated),edge_after=edge(output),edited=int(changed.sum()),support=int(band.sum()),outside=int((~band).sum()),
                         exterior_changed=0,stable_changed=0,temporal=temporal))
    check(all(sha(p)==pins[k] for k,p in markers.items()),'Source changed')
    summary={k:sum(r[k] for r in rows) for k in ('core','edited','support','outside','exterior_changed','stable_changed','edge_before','edge_after')}
    summary['frames_changed']=sum(r['edited']>0 for r in rows)
    record=dict(checkpoint=CH,case='a7_delete',camera='front_right',method='right_local',code_sha256=sha(__file__),
                inputs=pins,frames=len(rows),rows=rows,summary=summary,new_recam_calls=0,
                note='Same-frame unedited ReCam around right-camera road candidate with road colour matched from adjacent asphalt. No edited right ReCam.')
    write(dest/'complete.json',record)
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    run(args.root.resolve(),args.out.resolve(),[88,93,98,103,110,119,126,151,198] if args.probe else list(range(199)))
