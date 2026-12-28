"""Direct all-beam numerical parity test on seed 394304 and provenance receipt."""
from cross import *
def main():
    masks=np.load(O/'seeds.npz')
    d=select();g=flags(d);c=counts(d)
    old=np.load(O/'cross.npz');new=np.load(O/'align.npz')
    idx=old['choose'];assert (new['choose']==idx).all()
    near=read(ROOT/'space.json')
    meta=read(M/'sweeps.json')
    assert [k['raw'] for k in meta['frames']]==train
    j=np.where(d['ids'][idx]==394304)[0][0]
    p=d['xyz'][idx][j]-meta['anchor']
    cap=d['raw'][idx][j]
    shift=np.asarray([near['offset_m'][str(f)]-near['offset_m'][str(cap)] for f in train])
    free=np.zeros((len(train),2),int)
    nearest=np.full_like(free,np.inf,dtype=float)
    for it,t in enumerate(train):
        if abs(t-int(cap))<5:continue
        file=M/'top'/f'{t:03}.npz'
        assert sha(file)==meta['frames'][it]['sha']
        with np.load(file) as s:
            o=s['origin'].astype(float);v=s['unit'].astype(float);r=s['r'];r2=s['r2'];allow=s['allow']
            v/=np.linalg.norm(v,axis=1,keepdims=True)
            rr=np.where(r2>0,np.minimum(r,r2),r)
            ego=s['ego'];boxes=s['boxes']
        endpoints=np.concatenate([o[u>0]+u[u>0,None]*v[u>0] for u in (r,r2)])
        for k,dz in enumerate([0.,shift[it]]):
            loc=p+np.array([0,0,dz])
            nearest[it,k]=np.linalg.norm(endpoints-loc,axis=1).min()
            x=loc-o;depth=(x*v).sum(1)
            dist=np.linalg.norm(x-depth[:,None]*v,axis=1)
            good=(depth>=2.5)&(depth<=35)&(depth+.4<rr)&allow&(dist<=.06)
            free[it,k]=(depth[good]+.4<slabs(o[good],v[good],ego,boxes)).sum()
    direct=np.stack((old['count'][:,j],new['count'][:,j]),axis=1)
    assert (free==direct).all()
    assert np.array_equal((nearest<=.12).sum(0),[d['near'][idx][j],new['near'][j]])
    assert np.array_equal((nearest<=.15).sum(0),[d['near15'][idx][j],new['near15'][j]])
    print('direct pass',free.sum(0),(nearest<=.12).sum(0))
    order=['initial','returns','audit','temporal','cross','space','align','verify']
    srcfiles=[ROOT/(name+'.py') for name in order]
    outputs=[ROOT/f for f in ('summary.json','temporal.json','cross.json','space.json','align.json')]
    inp=[R/'config_C.json',P/'points3d.ply',P/'transform_matrix.txt',Path(cfg['capture_box_mask']),Path(cfg['front3_views']),M/'sweeps.json',S,R/'cache/road_map.npz']
    by_time={name:np.histogram(d['raw'][mask],bins=[0,5,10,15,25,35,55,75,199])[0].tolist() for name,mask in g.items() if name in ['road_9x9','high_and_wide','review']}
    full=np.zeros(len(idx),bool);full[idx]=screen(old['count'],d['xyz'][idx]-meta['anchor'],old['org'])[0]
    final=g['review']&full
    h15=c['H15']
    highwide=g['high_and_wide']
    top=int(h15[highwide].sum())
    out=dict(runtime='/root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu',order=order,output_arrays_remote_only=str(O),
      no_train_no_gpu=True,inputs={str(p):sha(p) for p in inp},files={p.name:sha(p) for p in srcfiles+outputs},
      ordinary_after=len(masks['ids']),unique=int(masks['unique'].sum()),ambiguous=int((~masks['unique']).sum()),cross_check='All first and second returns. Brute force point-to-beam distances, same OBB slab helper. 160 rows before and after. Skip capture +/- 4 inclusive.',free_counts_mismatch=int((free!=direct).sum()),target_minimum_endpoint_m=nearest.min(0).round(5).tolist(),
      by_time_bins=[0,5,10,15,25,35,55,75,199],by_time=by_time,review_and_crossing=metrics(final,c),review_and_crossing_other=metrics(final&(d['ids']!=394304),c),
      h15_fraction_target_of_highwide=round(float(h15[d['ids']==394304].sum()/top),6), 
      caveats=['Surviving family size is not a ground-truth error label. Semantic poles and road proxies are not manual labels. Thresholds are descriptive.', 
               'Offset testing is spatial on the same training scans, not temporal holdout. Framewise shifts may absorb other errors; no absolute gauge or pose cause is implied.',
               'A consistency test in a translated point/ray frame is not a corrected reconstruction. Camera/actor/world synchronization, depth supervision, editing and simulation remain untested.'])
    print('candidate',out['review_and_crossing'],out['target_minimum_endpoint_m'])
    save(ROOT/'verify.json',out)
if __name__=='__main__':main()
