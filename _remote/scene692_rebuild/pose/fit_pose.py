"""Bounded monocular pose initialization using only scene 692 training measurements.

The manual rig uses SMPL joint ordering. No licensed template is used by this fit.
All axes and offsets are local to the selected crossing pedestrian. A fit never changes the world track.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

import rig

from prepare_actor import STAGES, ROOT, HEIGHT, N, sha
SCALE=HEIGHT/1.53
MODEL='fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'
JOINTS=[16,17,18,19,20,21,1,2,4,5,7,8]
EDGES=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
       (11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    packet=json.loads(path.read_bytes())
    if packet['sha256']!=MODEL or packet['fit_only'] is not True:
        raise ValueError("Expected the training-only Keypoint R-CNN record")
    stage=packet['stage']
    rows=packet['views']
    ids=[x['raw'] for x in rows]
    if (ids != sorted(set(ids)) or any(x%5==4 or x not in STAGES[stage] for x in ids)):
        raise ValueError("Duplicate, validation or wrong-stage input")
    used=[]
    for row in rows:
        if row['score']<.60:
            continue
        q,uv,p=map(lambda k: np.array(row[k]),('quality','uv','projection'))
        if q.shape!=(17,) or uv.shape!=(17,2) or p.shape!=(3,4):
            raise ValueError('Unexpected keypoint dimensions')
        if not all(np.isfinite(v).all() for v in (q,uv,p,row['height'],row['score'])):
            raise ValueError("Nonfinite detection")
        if row['height']<22 or p[2,3]<=0:
            continue
        # Gate poorly localized detections by geometry before fitting.
        xy=(uv-p[:2,3]/p[2,3])/row['height']
        ok=(np.abs(xy[:,0])<.52)&(np.abs(xy[:,1])<.66)&(q>1)
        if ok[5:].sum()<4 or ok[11:].sum()<2 or np.linalg.norm(xy[5:13].mean(0))>.40:
            continue
        used.append(row)
    if not used:
        raise ValueError('No localizable training-time pedestrian measurements')
    return stage,used,sorted(set(ids)-{x['raw'] for x in used})


def shoulder(roll,pitch):
    # R_y(pitch) R_x(roll), converted to local joint log coordinates.
    a,b=roll*.5,pitch*.5
    s,c=a.sin(),a.cos()
    u,v=b.sin(),b.cos()
    xyz=torch.stack((v*s,u*c,-u*s),-1)
    n=xyz.norm(dim=-1)
    return xyz*(2*torch.atan2(n,c*v)/n)[:,None]


def decode(x):
    a=x.tanh()
    pose=x.new_zeros((len(x),24,3))
    pose[:,0,2]=.24*a[:,0]
    pose[:,6,1]=.025+.16*a[:,1]
    for s,side in ((0,1),(1,-1)):
        pose[:,1+s,1]=-.12+.82*a[:,2+s]
        pose[:,1+s,0]=.105*a[:,4+s]
        pose[:,4+s,1]=.015+1.38*torch.sigmoid(x[:,6+s]-1.65)
        pose[:,7+s,1]=-.7*(pose[:,1+s,1]+pose[:,4+s,1])
        roll=-side*(1.46+.17*a[:,8+s])
        pitch=.09+.74*a[:,10+s]
        pose[:,16+s]=shoulder(roll,pitch)
        # Elbows flex forward. The distant wrist is often occluded.
        pose[:,18+s,2]=-side*(.04+2.28*torch.sigmoid(x[:,12+s]+(-.85 if s==0 else .55)))
    shift=torch.stack((.115*a[:,14],.06*a[:,15],.105*a[:,16]),-1)
    return pose,shift


def project(points,mat):
    h=points@mat[:,:,:3].transpose(1,2)+mat[:,:,3,None].transpose(1,2)
    return h[:,:,:2]/h[:,:,2:].clamp_min(1e-5)


def fit(rows):
    def tensor(x):
        return torch.as_tensor(np.array(x),device='cpu',dtype=torch.float32)
    m,uv,q,score,height,ids=[tensor([row[k] for row in rows])
                             for k in ('projection','uv','quality','score','height','raw')]
    j=rig.rest_joints(height=HEIGHT,device=m.device)
    idx=torch.tensor(JOINTS,device=m.device)
    face=tensor([[.078,0,-.018],[.063,.031,.017],[.063,-.031,.017],
                 [0,.071,.008],[0,-.071,.008]])
    # The estimated COCO hip lies higher on the pelvis than the rotation pivot.
    bias=tensor([[0,0,.00]]*6+[[0,0,.045]]*2+[[0,0,0]]*4)
    reliability=tensor([.27,.12,.12,.18,.18,.85,.85,.63,.63,.46,.46,.73,.73,1,1,1,1])
    qeff=torch.sigmoid((q-3.)*.8)
    weight=qeff*reliability[None]*score[:,None].square()
    center=m[:,:2,3]/m[:,2:,3]
    radius=(uv-center[:,None]).abs()/height[:,None,None]
    weight*=((radius[:,:,0]<.52)&(radius[:,:,1]<.66))
    # A single visible leg can produce duplicate left and right keypoints.
    for k in (13,15):
        overlap=(uv[:,k]-uv[:,k+1]).norm(dim=1)<.027*height
        weight[:,k:k+2]*=1.-.56*overlap[:,None]
    gap=ids[1:]-ids[:-1]
    adjacent=(gap<=3).float()
    controls=torch.zeros(len(rows),17,device=m.device,requires_grad=True)
    nsteps=164
    opt=torch.optim.Adam([controls],lr=.07)
    def predict(pose,shift):
        x,R=rig.fk(pose,j)
        x=x+shift[:,None]
        head=(SCALE*face)@R[:,15].transpose(1,2)+x[:,15:16]
        xy=project(torch.cat([head,x.index_select(1,idx)+bias*SCALE],1),m)
        return xy,x
    def closure():
        pose,shift=decode(controls)
        pred,xyz=predict(pose,shift)
        residual=(pred-uv).norm(dim=-1)*HEIGHT/height[:,None]
        # Cauchy reprojection robustifies large errors from occlusion swaps.
        data=(weight*torch.log1p((residual/.075).square())).sum(1)/7.
        prior=.004*controls.square().sum(1)+.038*shift.square().sum(1)/(.10**2)
        leg=pose[:,1:3,1]+.5*pose[:,4:6,1]
        prior=prior+.065*leg.sum(1).square()
        sole=xyz[:,10:12,2]/SCALE-.040
        prior=prior+.15*torch.relu((-.79-sole)/.08).square().mean(1)
        prior=prior+.08*torch.relu((sole.min(1).values+.71)/.08).square()
        state=torch.cat([pose.flatten(1),shift*6],1)
        velocity=state.diff(dim=0)/gap[:,None]
        dv=velocity.diff(dim=0)
        smooth=(.048*velocity.square().sum(1)*adjacent).sum()
        smooth=smooth+(.067*dv.square().sum(1)*adjacent[1:]*adjacent[:-1]).sum()
        return (data+prior).sum()+smooth,pred,pose,shift
    with torch.no_grad():
        base,initial,_,_=closure()
    for k in range(nsteps):
        opt.param_groups[0]['lr']=.003+.067*(.5+.5*math.cos(math.pi*k/nsteps))
        opt.zero_grad(set_to_none=True)
        loss=closure()[0]
        loss.backward()
        opt.step()
    with torch.no_grad():
        final,pred,pose,shift=closure()
        if not torch.isfinite(final) or not torch.isfinite(controls.grad).all() or final>base+1e-4:
            raise ValueError('Invalid optimization')
        err=(pred-uv).norm(dim=-1)
        prev=(initial-uv).norm(dim=-1)
        def wmae(x):
            return float((x*weight).sum()/weight.sum())
        stats=dict(iterations=nsteps,initial_objective=float(base),final_objective=float(final),
                   initial_weighted_px=wmae(prev),weighted_px=wmae(err),
                   weighted_fraction_height=wmae(err/height[:,None]),
                   max_local_shift_m=float(shift.norm(dim=1).max()))
        for i,r in enumerate(rows):
            r.update(initial_error_px=float((prev[i]*weight[i]).sum()/weight[i].sum()),
                     error_px=float((err[i]*weight[i]).sum()/weight[i].sum()),mass=float(weight[i].sum()))
    return pose.detach().cpu().numpy(),shift.detach().cpu().numpy(),pred.detach().cpu().numpy(),stats


def expand(stage,rows,fit_pose,fit_shift):
    times=np.array([x['raw'] for x in rows])
    pose=np.zeros((198,24,3),'f')
    offset=np.zeros((198,3),'f')
    measured=np.zeros(198,bool)
    measured[times]=True
    valid=measured.copy()
    pose[times],offset[times]=fit_pose,fit_shift
    interpolated=[]
    boundary=[]
    # Only presence metadata is consulted for timestamps without detections.
    with np.load(ROOT/'poses.npz',allow_pickle=False) as f:
        present=f['present'].astype(bool)
    assert present[times].all()
    for t in STAGES[stage]:
        if not present[t] or measured[t]:
            continue
        i=np.searchsorted(times,t)
        near=int(times[np.abs(times-t).argmin()])
        if abs(near-t)>2 or not present[min(t,near):max(t,near)+1].all():
            continue
        if (0<i<len(times) and times[i]-times[i-1]<=4 and present[times[i-1]:times[i]+1].all()):
            a,b=times[i-1],times[i]
            u=(t-a)/(b-a)
            pose[t]=(1-u)*pose[a]+u*pose[b]
            offset[t]=(1-u)*offset[a]+u*offset[b]
            interpolated.append(t)
        elif t%5==4:
            continue
        else:
            pose[t],offset[t]=pose[near],offset[near]
            boundary.append(t)
        valid[t]=True
    return dict(pose=pose,offset=offset,joints=rig.rest_joints(height=HEIGHT).numpy(),valid=valid,measured=measured),interpolated,boundary


def preview(stage,rows,pred,out):
    tiles=[]
    for row,fitted in zip(rows,pred):
        t=row['raw']
        assert t%5!=4
        if stage=='all' and t not in (0,38,70,80,90,96,118,125,150,180,197):
            continue
        image=cv2.imread(str(ROOT/'inputs'/f'{t:03d}.png'))
        crop_origin=np.array(row['origin'])
        mat=np.array(row['projection'])
        center=mat[:2,3]/mat[2,3]
        w=round(row['height']*.81)
        origin=np.rint(center-w).astype(int)
        crop=cv2.getRectSubPix(image,(2*w,2*w),tuple((origin+w-.5-crop_origin).astype(np.float32)))
        d=218
        rgb=cv2.resize(crop,(d,d))
        row_tiles=[rgb.copy()]
        for i,source in enumerate((np.asarray(row['uv']),fitted)):
            tile=rgb.copy()
            xy=np.rint((source-origin+.5)*d/(2*w)-.5).astype(int)
            for a,b in EDGES:
                if i:
                    color=(80,230,255) if b%2 else (255,211,70)
                else:
                    color=(116,252,120) if min(row['quality'][a],row['quality'][b])>3 else (113,109,190)
                cv2.line(tile,tuple(xy[a]),tuple(xy[b]),color,2,cv2.LINE_AA)
            row_tiles.append(tile)
        for tile,name in zip(row_tiles,[f'raw{t:03d}','COCO',f'Fit {row["error_px"]:.1f}px']):
            cv2.putText(tile,name,(6,20),cv2.FONT_HERSHEY_SIMPLEX,.54,(0,0,0),3)
            cv2.putText(tile,name,(6,20),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),1,cv2.LINE_AA)
        tiles.append(np.hstack(row_tiles))
    if tiles and not cv2.imwrite(str(out/'preview.jpg'),np.vstack(tiles)):
        raise OSError('preview')
    return len(tiles)


def main(src,out):
    if out.exists():
        raise FileExistsError(out)
    stage,rows,unused=read(src)
    from detect import __file__ as detector
    doc=json.loads(src.read_bytes())
    assert doc['inputs_sha']==sha(ROOT/'inputs.json') and doc['detector_sha']==sha(Path(detector))
    assert sha(ROOT/'poses.npz')==json.loads((ROOT/'cameras.json').read_bytes())['poses_sha']
    torch.set_num_threads(1)
    start=time.monotonic()
    p,d,uv,stats=fit(rows)
    elapsed=time.monotonic()-start
    data,interp,held=expand(stage,rows,p,d)
    active=data['valid']
    pairs=active[1:]&active[:-1]
    if pairs.any():
        angle=np.linalg.norm(np.diff(data['pose'],axis=0)[pairs],axis=-1)
        stats.update(adjacent_pairs=int(pairs.sum()),max_joint_delta_rad=float(angle.max()),
                     max_offset_delta_m=float(np.linalg.norm(np.diff(data['offset'],axis=0)[pairs],axis=1).max()))
    assert not data['measured'][4::5].any()
    assert np.isfinite(data['pose']).all() and np.isfinite(data['offset']).all()
    out.mkdir(parents=True)
    np.savez(out/'rig.npz',**data)
    ntiles=preview(stage,rows,uv,out)
    report=dict(stage=stage,rig=rig.PROBE_KIND,smpl_template=False,space='actor-local metres, rotation vectors in radians',
                source_sha=digest(src),script_sha=digest(__file__),rig_code_sha=digest(rig.__file__),rig_sha=digest(out/'rig.npz'),
                device='cpu',height_m=HEIGHT,fit_seconds=elapsed,metrics=stats,measured=int(data['measured'].sum()),
                valid=int(active.sum()),interpolated=interp,endpoint_hold=held,rejected=unused,
                heldout_inputs=0,preview_rows=ntiles,preview_columns=['training photo','Keypoint RCNN','projected joint fit'],
                rows=[{k:r[k] for k in ['raw','camera','iou','height','score','mass','initial_error_px','error_px']} for r in rows])
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k:v for k,v in report.items() if k not in ('rows','preview_columns')})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    main(args.input,args.out)
