"""One immutable geometry overlay. Reassign redundant point slots to observed surfaces."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cover_beams import *
def voxel(x,cell):
    a=np.floor(x/cell).astype('i8')
    assert np.max(abs(a))<32000
    return a@np.array([1,65536,65536**2])
def before():
    p=I/'seeds/native_capture_mask.npz'
    rec=read(I/'seeds/native_selection.json')
    assert digest(p)==rec['native_mask_sha256']
    original=arrays(p)['xyz_model']
    n=rec['ordinary_after']
    assert len(original)==rec['total_after']==n+rec['observed_road_after']
    return original,n
def sample(files):
    xyz0,n=before()
    xyz=xyz0.astype('d')/scale
    # Keep one representative in every occupied 6cm cell, and all special road seeds.
    dup=np.ones(n,bool)
    dup[np.unique(voxel(xyz[:n],.06),return_index=True)[1]]=False
    slots=np.flatnonzero(dup)
    # Preserve the last representative of every already covered region.
    levels=[];counts=[]
    for i in range(199):
        p=N/f'rays_{i:03}.npz';assert digest(p)==files[p.name]
        a=arrays(p)['hits']
        a=a[np.unique(a['beam'],return_index=True)[1]]
        levels.append(a)
    a=np.concatenate(levels)
    del levels
    # Fixed, isotropic candidate grid. Choose an actual ray with least witness discrepancy.
    index=np.argsort(a['dist'],kind='stable')
    keys=voxel(a['xyz'][index],.10)
    _,ix,freq=np.unique(keys,return_index=True,return_counts=True)
    a=a[index[ix]]
    del keys,index,ix
    print('cells',len(a),'slots',len(slots));space()
    dist=cKDTree(xyz).query(a['xyz'],workers=1)[0]
    # Favor repeatedly seen gaps. A second scan is required even for one-hit voxels.
    priority=np.minimum(dist,.4)*np.sqrt(np.minimum(freq,16))
    choose=np.argsort(-priority,kind='stable')[:2*len(slots)]
    choose=choose[dist[choose]>.05]
    a=a[choose];dist=dist[choose];freq=freq[choose]
    xyz_new=(a['xyz'].astype('d')*scale).astype('f')
    dynamic=np.concatenate([sr.model(sr.load(sr.paths(t))[0]) for t in sr.act])
    gap=cKDTree(dynamic).query(xyz_new,workers=1)[0]/scale
    bad=sr.reject_static(sr.bank(),xyz_new)
    keep=np.flatnonzero((~bad)&(gap>.10))[:len(slots)]
    assert len(keep)>0
    slots=slots[:len(keep)]
    xyz_new=xyz_new[keep];rec=a[keep]
    assert not sr.reject_static(sr.bank(),xyz_new).any() and not (gap[keep]<=.10).any()
    final=xyz0.copy()
    final[slots]=xyz_new
    assert np.array_equal(np.unique(voxel(xyz[:n],.06)),np.unique(voxel(xyz[:n][~dup],.06)))
    # One neighboring point radius approximates the original KNN Gaussian scale.
    delta=cKDTree(final.astype(float)/scale).query(xyz_new/scale,k=4,workers=1)[0][:,1:]
    radius=np.clip(np.sqrt((delta**2).mean(1)),.04,.18)
    sig=np.repeat(radius[:,None],3,1)
    road=rec['ground']
    sig[road,2]=.018
    axis=PL[:3]/np.linalg.norm(PL[:3]);x=np.array([1.,0.,0.]);x-=axis*axis[0];x/=np.linalg.norm(x)
    rot=sr.Rotation.from_matrix(np.stack([x,np.cross(axis,x),axis],1)).as_quat()[[3,0,1,2]]
    rotation=np.tile([1.,0.,0.,0.],(len(slots),1));rotation[road]=rot
    files['overlay.npz']=save('overlay.npz',rows=slots,old=xyz0[slots],xyz=xyz_new,observations=rec,
         sigma=(sig*scale).astype('f'),rotation=rotation.astype('f'))
    stats=dict(static_count=len(xyz0),ordinary=n,protected_road=len(xyz0)-n,reassigned=len(slots),ground=int(road.sum()),
         source_ignored_road=int(rec['unknown'].sum()),all_time_body_intersections=0,dynamic_min_m=float(gap[keep].min()),
         prior_distance_m=np.quantile(dist[keep],[0,.5,.9,1]).tolist(),acquisitions=len(set(rec['raw'])),
         screened_body=int(bad.sum()),screened_dynamic=int((gap<=.10).sum()),retained_occupied_voxels=int((~dup).sum()))
    print('placed',stats);space()
    return stats,xyz0,final
def metrics(x,r):
    return dict(rays=len(r),within_15cm=int((x[r]<=.15).sum()),within_30cm=int((x[r]<=.30).sum()),sum_clipped_m=float(np.minimum(x[r],1).sum()))
def assess(files,xyz0,xyz1):
    baseline,final=[cKDTree(x.astype('d')/scale) for x in (xyz0,xyz1)]
    seen={};counts={c:Counter() for c in CAMS}
    for i in range(199):
        a=arrays(N/f'rays_{i:03}.npz')['hits']
        for k,c in enumerate(CAMS):
            d=a[a['cam']==k]
            # Expand only color and opacity to adjacent road pixels. Depth remains strictly measured.
            _,road,img,lab,ok=eligibility(i,k)
            hit=np.zeros(lab.shape,'B')
            hit.ravel()[d['pix'][d['ground']]]=1
            nearby=cv2.dilate(hit,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))).astype(bool)&road
            reveal=nearby&(lab==255)&~labels(i,k)['road_ok']
            assert not ((lab>0)&(lab<255)&nearby).any()
            counts[c].update(road_support=int(nearby.sum()),new_rgb=int(reveal.sum()),anchors=len(d),rgb_only_anchors=int(d['new'].sum()))
            name=f'road_{i:03}_{k}.npz'
            files[name]=save(name,nearby=np.packbits(nearby),reveal=np.packbits(reveal))
        # Deterministic audit sample, never used to rank cells. Includes non-selected and selected points.
        a=a[::7]
        for tag,tree in [('before',baseline),('after',final)]:
            x=tree.query(a['xyz'],workers=1)[0]
            for scope,use in [('all',np.ones(len(a),bool)),('ground',a['ground']),('additional',a['new']),('non_ground',~a['ground'])]:
                seen.setdefault(scope,{}).setdefault(tag,Counter()).update(metrics(x,np.flatnonzero(use)))
        if i%50==0:print('checked',i);space()
    return seen,counts
def main():
    assert sys.argv[1:] in (['--write'],['--verify'])
    rays=read(N/'rays.json')
    assert rays['source']==digest(HERE/'cover_beams.py') and rays['sensor']==digest(ROC)
    files=dict(rays['files']);files['rays.json']=digest(N/'rays.json')
    stats,xyz0,xyz1=sample(files)
    coverage,masks=assess(files,xyz0,xyz1)
    d=dict(schema='static.support.v1',source=digest(__file__),files=files,initial=stats,sample_every=7,
       nearest_m=coverage,cameras=masks,provenance=rays['totals'],input_sha=rays['scans'],calibration=rays['sensor'])
    if sys.argv[1]=='--verify':assert (N/'manifest.json').is_file()
    print('complete',report('manifest.json',d),coverage,masks);space()
if __name__=='__main__':main()
