"""Run after seed_prepare.py, seed_select.py and seed_road.py. All commands use python -IB."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seed_road import *
sys.path.insert(0,str(HERE.parents[1]/'motion_proj/hyporender'))
import instance_quality as iq

def check_rows(rec):
    pc=arrays(S/'pcd_rows.npz')
    x=[]
    for a in [0]+act:
        f=paths(a)
        xyz,r=load(pin(f,rec['files'][f.name]))
        take=pc['owner']==a
        check(len(xyz)==n(take) and np.array_equal(r,pc['raw'][take]),'file rows',a)
        check(np.all(pc['owner'][sum(map(len,x)):sum(map(len,x))+len(xyz)]==a),'file order',a)
        x.append(xyz)
    xyz=np.concatenate(x)
    check(len(xyz)==STATIC+DYNAMIC and n(pc['owner']==0)==STATIC,'initial count')
    road=arrays(S/'road_sources.npz')
    zone=arrays(C/'road_map.npz')
    index=road['indptr']
    check(len(index)==len(zone['xyz'])+1 and index[0]==0 and index[-1]==len(road['raw'])
          and (np.diff(index)>0).all() and len(road['beam'])==index[-1],'road provenance')
    for k in ('xyz','rgb','normal','rmse_m','views','rgb_spread'):
        check(np.isfinite(zone[k]).all() and len(zone[k])==len(zone['xyz']),'road field',k)
    check(np.allclose(np.linalg.norm(zone['normal'],axis=1),1,atol=1e-6),'road normals')
    plane,stats=fit()
    check(np.allclose(plane,zone['plane'],atol=1e-7) and
          np.allclose(plane,read(S/'plane.json')['plane_model'],atol=1e-12),'SGCM replay')
    source_xyz=np.empty((len(road['raw']),3),'f')
    source_rgb=np.empty_like(source_xyz)
    ordered=np.argsort(pc['raw'],kind='stable')
    timed=np.argsort(road['raw'],kind='stable')
    ranges=np.searchsorted(pc['raw'][ordered],np.arange(200))
    rr=np.searchsorted(road['raw'][timed],np.arange(200))
    sensor=hashlib.sha256()
    evidence=defaultdict(Counter)
    counts=Counter()
    max_error=0.
    for i in RAW:
        sel=ordered[ranges[i]:ranges[i+1]]
        rows=timed[rr[i]:rr[i+1]]
        sensor.update(frame_paths(i)[0].read_bytes())
        pts,ego=scan(i)
        ids=pc['beam'][sel]
        owners=pc['owner'][sel]
        cameras=pc['camera'][sel]
        check(len(rows)>0 and n(owners==0)>0 and n(owners>0)>0,'missing time',i)
        check(np.all((ids>=0)&(ids<len(pts))) and len(np.unique(ids))==len(ids),'source IDs',i)
        converted=world(pts[ids],ego)
        check(np.array_equal(xyz[sel],converted.astype('f')),'world xyz',i)
        max_error=max(max_error,float(np.max(np.linalg.norm(xyz[sel]-converted,axis=1))))
        beam=road['beam'][rows]
        check(len(np.unique(beam))==len(beam) and np.all((beam>=0)&(beam<len(pts))),'road source IDs',i)
        masks=[labels(i,k) for k in range(3)]
        d=arrays(candidate(i))
        # Re-evaluate acquisition boxes directly against retained returns. Include
        # all object types and unretained tracks, not just active roster members.
        blocked,expected=box_audit(pts[ids],FRAMES[i])
        static_ok=static_eligible(pts[ids],i,np.flatnonzero(blocked),masks)
        findings=iq.validate_initial_points(ids.tolist(),owners.tolist(),act,expected.tolist(),static_ok.tolist())
        check(not findings,'source failure',i,findings)
        check(not box_audit(pts[beam],FRAMES[i])[0].any(),'foreground road source',i)
        check((cameras[owners==0]==-1).all() and np.isin(cameras[owners>0],[0,1,2]).all(),'camera binding',i)
        allowed,extra,_=dynamic_eligible(i,d,masks)
        verified=np.full(len(pts),-1,dtype='i2')
        for a in (allowed,extra):
            verified[a[:,0]]=a[:,1]*3+a[:,2]
        dyn=owners>0
        check(np.array_equal(verified[ids[dyn]],owners[dyn]*3+cameras[dyn]),'unverified exposure',i)
        for a in np.unique(owners[dyn]):
            use=owners==a
            evidence[int(a)].update(returns=n(use),native=n(use&(cameras==0)),left=n(use&(cameras==1)),
                 right=n(use&(cameras==2)),raws=1,formerly_held=n(use) if i%5==4 else 0)
        cloud,rgb,_,src=frame(i,plane)
        order=rows[np.argsort(beam)]
        check(np.array_equal(road['beam'][order],src),'road contributor replay',i)
        source_xyz[order]=cloud;source_rgb[order]=rgb
        target=arrays(C/f'road_target_{i:03}.npz')
        vis=target['visible'];hid=target['hidden'];cell=target['ids'];u,v=target['xy'].T
        check(len(vis)>0 and np.all(vis^hid) and len(np.unique(v*480+u))==len(vis),'road pixel',i)
        check((masks[0]['static_ok'][v[vis],u[vis]]).all() and
              np.isin(masks[0]['train'][v[hid],u[hid]],act).all(),'ignored road target',i)
        c=camera(i)
        xy,z,valid=project(zone['xyz'],c['w2c'],c['k'])
        check(valid[cell].all() and np.array_equal(xy[cell],target['xy']),'road projection',i)
        z=z[cell];depth=c['depth'][0,v,u]
        check((depth>0).all() and (abs(z-depth)[vis]<(.3+.02*z[vis]/scale)*scale).all()
              and not c['sky'][v[vis],u[vis]].any() and (z[hid]>depth[hid]+.30*scale).all()
              and (zone['views'][cell[hid]]>=2).all() and (zone['rmse_m'][cell[hid]]<.12).all(),'depth rule',i)
        counts.update(visible=n(vis),under_vehicle=n(hid),under_previous_split=n(hid) if i%5==4 else 0)
        if i%75==0:space(i)
    check(sensor.hexdigest()==laser['scans'] and max_error<.0005,'source scan SHA or rounding')
    check(set(evidence)==set(act),'omitted actor')
    for a,row in evidence.items():
        plan=rec['actors'][str(a)]
        check(row['returns']==plan['total'] and row['left']+row['right']==plan['side_added']
              and row['raws']==plan['raws'],'actor receipt',a)
    # Exact median, color witness and distinct-frame count per occupied cell,
    # grouped by contributor count to bound allocations.
    cells=np.diff(index)
    for size in np.unique(cells):
        groups=np.flatnonzero(cells==size)
        for lo in range(0,len(groups),1024):
            g=groups[lo:lo+1024]
            ii=index[g,None]+np.arange(size)
            local=source_xyz[ii];colors=source_rgb[ii];raw=road['raw'][ii]
            med=np.median(colors,axis=1)
            best=np.argmin(np.sum((colors-med[:,None])**2,axis=2),axis=1)
            check(np.array_equal(np.median(local,axis=1),zone['xyz'][g]) and np.array_equal(med,zone['rgb'][g])
               and np.array_equal(raw[np.arange(len(g)),best],zone['source_raw'][g])
               and np.array_equal(1+np.count_nonzero(np.diff(raw,axis=1),axis=1),zone['views'][g]),'cell provenance',size)
    return dict(verified=len(xyz),static=STATIC,dynamic=DYNAMIC,matched_road_contributors=len(road['raw']),
        actors=evidence,views=597,raws=199,targets=counts,max_world_rounding_m=max_error,
        same_scan_duplicates=0,wrong_owner=0,static_foreground=0,dynamic_exposure_conflicts=0,road_foreground_sources=0)

def native_replay():
    xyz,keep,ids,near,boxes=native()
    trace=arrays(S/'seed_rows.npz')
    check(np.array_equal(trace['road_ids'],ids) and np.array_equal(trace['native'],keep)
        and np.array_equal(trace['uid'][keep],np.arange(n(keep))),'bootstrap order')
    mask_path=S/'native_capture_mask.npz';rc=S/'native_selection.json'
    selection=read(rc)
    check(selection['after_distance']==near and selection['body_count']==boxes
          and selection['total_after']==len(xyz) and selection['dynamic_count']==DYNAMIC
          and selection['observed_road_before']==len(ids) and selection['ordinary_after']==n(keep),'native totals')
    check(selection['first_stage_cap']==DYNAMIC+(CAP-DYNAMIC)//2 and DYNAMIC<CAP,'cap')
    # Run the actual mask routine on a CPU row adapter. No renderer, kernels or optimizer steps.
    sys.path.insert(0,str(R/'code'))
    pin(R/'code/capture_box_init.py','c35b7c495bdaec5eb4e004f35bb8cbe8da3fa0664117cea718d4596b3fa36b88')
    import torch
    import capture_box_init
    torch.set_num_threads(1)
    class Rows:
        def __init__(self):
            self.get_xyz=torch.from_numpy(xyz.astype('f'))
            self.research_uid=torch.arange(len(xyz))
            self._sgcm_lineage_ids=self.research_uid.clone()
            self.surgery=None
            self.optimizer=SimpleNamespace(state={},param_groups=[dict(name='xyz',params=[self.get_xyz])])
        def prune_points(self,reject):
            self.get_xyz=self.get_xyz[~reject]
            self.research_uid=self.research_uid[~reject]
            self._sgcm_lineage_ids=self._sgcm_lineage_ids[~reject]
            self.optimizer.param_groups[0]['params'][0]=self.get_xyz
    result=capture_box_init.apply_capture_mask(Rows(),mask_path,rc)
    check(not torch.cuda.is_initialized() and result['removed']==0 and result['rows_after']==len(xyz),'mask replay')
    return result
def main():
    space('verify')
    manifest=bind()
    geom=read(S/'geometry.json');rec=read(S/'selection.json')
    check(geom['source']==digest(HERE/'seed_road.py') and rec['source']==digest(HERE/'seed_select.py') and
          rec['manifest']==geom['manifest']==manifest and rec['preparation']==digest(S/'sources.json'),'stale inputs')
    for name,h in geom['files'].items():pin(S/name,h)
    for i in RAW:pin(candidate(i),PROOF['files'][candidate(i).name])
    totals=check_rows(rec)
    check(totals['targets']['visible']==geom['counts']['visible'] and
          totals['targets']['under_vehicle']==geom['counts']['under_vehicle'],'target totals')
    replay=native_replay()
    findings=[]
    for a,row in totals['actors'].items():
        if row['returns']<20 or row['raws']<2:
            findings.append(iq.issue('SPARSE_ACTOR','review','Single-scan or sparse initialization. No synthetic points added.',
                actor=f'a{a-1}',count=row['returns'],raws=row['raws']))
    check(bind()==manifest,'labels changed')
    files={str(p.relative_to(S)):digest(p) for p in sorted(S.rglob('*')) if p.is_file()}
    report=dict(status='VERIFIED_199',schema='scene065.seed.audit.v1',mask_manifest_sha256=manifest,
          geometry=digest(S/'geometry.json'),files=files,summary=totals,capture_cpu=replay,findings=findings,
          code={p.name:digest(p) for p in HERE.glob('seed_*.py')},quality=digest(iq.__file__),
          scope='CPU replay from raw measured returns. Full-timeline S1 prior with existing interpolated corrections. CPU capture-order adapter, no CUDA training or rendering.')
    save(HERE/'seed_audit.json',report)
    space('verified');print('VERIFIED_199',totals['targets'],replay['rows_after'],findings,digest(HERE/'seed_audit.json'))
if __name__=='__main__':main()

