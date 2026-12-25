from measure import *
import gzip
def weighted(rs,k,field):return float(np.average([r[k][field] for r in rs],weights=[r[k]['n'] for r in rs]))
def summarize(rs):
    def count(k):return int(sum(r[k] for r in rs))
    def pool(k):
        values=np.concatenate([r[k] for r in rs])
        return summary(values)
    return dict(views=len(rs),n=count('n'),strong=count('strong'),strict=count('strict'),weak=count('weak'),
        very_strong=count('very_strong'),far_edge=count('far_edge'),far_count=count('far_count'),
        road_alpha=pool('road_alpha'),road_mae=pool('road_mae'),road_depth=pool('road_depth'),
        road_deleted_depth=pool('road_deleted_depth'),road_mae_after=pool('road_mae_after'),
        region_rgb_avg=np.mean([r['region_rgb'] for r in rs],0).tolist(),
        vehicle_core=count('vehicle_core'),core_low=count('core_low'),core_visible=pool('core_visible'),
        deleted_poor=count('deleted_poor'),deleted_hole_lt10=count('deleted_hole_lt10'),
        core_rgb=pool('core_rgb'),vehicle_iou=float(np.mean([r['vehicle_iou'] for r in rs])),
        silhouette_recall=float(np.mean([r['silhouette_recall'] for r in rs])),
        other_hits=count('other_hits'),other_n=count('other_n'),
        other_rgb_gt5=count('other_rgb_gt5'),other_rgb_n=count('other_rgb_n'),
        outside_changed=count('outside_changed'),outside=count('outside'),
        psnr=float(np.mean([r['psnr'] for r in rs])),shadow_max=max(r['shadow_max'] for r in rs))
def collect(d,i,k):
    o=d['o'];valid=d['valid']
    car=valid&np.isin(d['sem'],range(13,19))
    target=car&(o==4)
    other=car&np.isin(o,[2,3,8,10,11,12,13,14,18,19,20,21,23,24,26])
    core=cv2.erode(target.astype('B'),np.ones((5,5),'B'))>0
    outside=valid&(cv2.dilate((o==4).astype('B'),np.ones((15,15),'B'))==0)
    x,y,z,owner,_=d['rays'].T;x=x.astype(int);y=y.astype(int)
    use=d['added'][y,x]&(owner==0)
    assert use.any()
    far=use&(cv2.distanceTransform((~car).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y,x]>=10)
    rr,cc=y[use],x[use]
    other_support=other[y,x]&(owner==o[y,x])
    strong=d['front_lower']>=.5
    hit=(d['a3']>=.5)&valid
    keep=d['keep'].astype('f');edit=d['delete'].astype('f');gt=d['gt'].astype('f')
    diff=abs(keep-edit).mean(2)>5
    error=abs(keep-gt).mean(2);after=abs(edit-gt).mean(2)
    return dict(raw=i,k=k,n=int(use.sum()),strong=int(strong[use].sum()),weak=int((d['front_lower'][use]>=.1).sum()),
        strict=int((d['front_strict'][use]>=.5).sum()),very_strong=int((d['front_lower'][use]>=.75).sum()),
        far_edge=int(strong[far].sum()),far_count=int(far.sum()),
        road_alpha=d['front_lower'][use],road_mae=error[rr,cc],road_mae_after=after[rr,cc],
        region_rgb=[float(x[d['added']].mean()) for x in (error,after)],
        road_depth=abs(d['depth'][rr,cc]-z[use]),road_deleted_depth=abs(d['delete_z'][rr,cc]-z[use]),
        core_visible=d['a3'][core],vehicle_core=int(core.sum()),core_low=int((~hit&core).sum()),
        deleted_poor=int((d['delete_alpha'][core]<.5).sum()),deleted_hole_lt10=int((d['delete_alpha'][core]<.1).sum()),
        core_rgb=error[core],vehicle_iou=float((hit&target).sum()/(hit|target).sum()),
        silhouette_recall=float((hit&target).sum()/target.sum()),
        other_hits=int(strong[other_support].sum()),other_n=int(other_support.sum()),
        other_rgb_gt5=int(diff[other].sum()),other_rgb_n=int(other.sum()),
        outside_changed=int(diff[outside].sum()),outside=int(outside.sum()),
        psnr=float(-10*np.log10(np.square((keep[valid]-gt[valid])/255).mean())),
        shadow_max=int(abs(keep-d['mute']).max()))
def compact(r):
    return {k:(summary(x) if isinstance(x,np.ndarray) else x) for k,x in r.items()}
def scores(ms):
    return {k:sum(r[k] for r in ms) for k in ['n','both','one','neither','close_both']}|{k:dict(
        n=sum(r[k]['n'] for r in ms),matched=sum(r[k]['matched'] for r in ms),close=sum(r[k]['close'] for r in ms),
        matched_depth_mae=float(np.average([r[k]['pose_z']['mean'] for r in ms],weights=[r[k]['matched'] for r in ms]))) for k in ('front','right')}
def main():
    prep=read(REC/'pre.json')
    base='p01';cap='c01'
    fp=read(REC/'footprint.json')
    tr=json.loads(gzip.decompress((W/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz').read_bytes()))
    logs=[read(REC/(k+'.json')) for k in (base,cap)]
    assert all(a['inputs']==sha(REC/'pre.json') and a['checkpoint']==PIN and a['source']==sha(HERE/'probe.py') for a in logs)
    info=read(REC/'c01_control.json')
    assert info['source']==sha(HERE/'cap.py') and info['base_log']==sha(REC/'p01.json')
    res=dict(variants=['p01','c01'],checkpoint=PIN,control=info,views={},summary={},pairs={},matched={},replay={},timing={},figures=read(REC/'figures.json'))
    now={};fixed=[]
    for log in logs:
        tag=log['tag']
        refs=[v for x in log['views'].values() for v in x['replay'].values()]
        res['replay'][tag]=dict(n=len(refs),exact=sum(r['max']==0 for r in refs),max=max(r['max'] for r in refs))
        res['timing'][tag]={k:log[k] for k in ('total_s','load_s','peak_mib','updates','hardware')}
        assert all(r['shadow_strength']==0 and r['delete_a3_max']==0 for r in log['views'].values())
        rows=[];ms=[]
        for i in FOUR+LATE:
            d={k:load(i,k,prep,[log]) for k in ([3] if i in LATE else CAM)}
            if i in FOUR:
                ms.append(match(i,[d[1],d[3]]))
                assert d[2]['a3'].max()==0 and np.array_equal(d[2]['keep'],d[2]['delete'])
            for k,x in d.items():
                key=f'{i:03}_{k}'
                if tag==base:
                    now[key]={z:hashlib.sha256(x[z].tobytes()).hexdigest() for z in ('delete','delete_z','delete_alpha','static','static_z','static_alpha')+ (('keep',) if k==2 else ())}
                else:
                    for z,v in now[key].items():assert hashlib.sha256(x[z].tobytes()).hexdigest()==v,(key,z)
                    fixed.append(key)
                if k!=2:rows.append(collect(x,i,k))
        res['views'][tag]=[compact(r) for r in rows]
        res['summary'][tag]={lab:summarize([r for r in rows if r['raw'] in rr and r['k'] in sets]) for lab,rr,sets in [
          ('four',FOUR,[1,3]),('front',FOUR,[1]),('right',FOUR,[3]),('late',LATE,[3])]}
        res['pairs'][tag]=ms
        res['matched'][tag]=scores(ms)
    res['unchanged_delete_static']=fixed
    res['fixed_mask']=dict(n=len(fixed),max_closure=max(x['mass_closure_max'] for l in logs for x in l['views'].values()))
    conf=read(ROOT/'runtime/config_C.json')
    align=[]
    for i in FOUR+LATE:
        w=prep['frames'][str(i)]
        f=tr['frames'][i]
        a=read(Path(conf['editable_observations'])/f'observations/{i:03d}.json')
        src=next(b for b in a['boxes'] if b['track']=='FDoqPvKui7wiOzIdTqqYiw')
        m=np.array(src['world_from_actor']).reshape(4,4)
        delta=float(np.linalg.norm(m[:3,3]+f['map_offset']-np.array(w['pose'])[:3,3]))
        yaw=float(abs(np.arctan2(m[1,0],m[0,0])-np.arctan2(w['pose'][1][0],w['pose'][0][0])))
        assert delta<.0001 and yaw<.0001
        align.append(dict(raw=i,offset_corrected_md=delta,yaw_rad=yaw,ego_a3_gap=w['ego_a3_axis_gap_m'],
            ego_hits=[w[t]['ego_hits'] for t in ('keep','delete')],pose_m=[v['pose_residual_m'] for v in logs[0]['views'].values() if v['raw']==i]))
    res['align']=align
    for band,rr in [('early',FOUR),('late',LATE)]:
        obs=[r for r in fp['rows'] if r['raw'] in rr and r['k']==3 and r['strong']]
        parts=np.average([r['parts'] for r in obs],axis=0,weights=[r['strong'] for r in obs])
        res[band+'_footprints']=dict(n=sum(r['strong'] for r in obs),categories=fp['axis'],optical_thickness=parts.tolist())
    save(REC/'comparison.json',res)
    for tag in res['variants']:
        print(tag,res['matched'][tag])
        for k,r in res['summary'][tag].items():
            print(k,*[r[y] for y in ['n','strong','strict','very_strong','far_edge','far_count','vehicle_core','core_low','deleted_poor']],
                *[round(r[y]['mean'],4) for y in ['road_alpha','road_mae','road_depth','core_rgb','core_visible']],round(r['vehicle_iou'],4),round(r['psnr'],3))
if __name__=='__main__':main()

