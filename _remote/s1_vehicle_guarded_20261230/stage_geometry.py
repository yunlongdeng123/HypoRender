"""Matched native V versus L, secondary V versus Z scoring. CPU-only. Example:
nice -n 15 /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu stage_geometry.py V05
Use --check to validate the selected historical Z and L pair without writing outputs.
"""
import os,sys,json,io,argparse,resource
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
if os.nice(0)<15:os.nice(15-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
B=Path(__file__).resolve().parent
D=B.parent/'s1_h35_20261227'
S=B.parent/'s1_vehicle_density_20261228'
sys.path.insert(0,str(D/'init_eval'))
import metrics as prior
from metrics import k,m,reg,cv2,np,RGB,FIXED,zscore,mean,tally
from road5 import previous as road, d
read=k.read
sha=k.sha
J=k.W/B.name
ROAD_CACHE=k.W/S.name/'score/road_reference'
PINS={
    S/'stage_geometry.json':'6ec8663f4a87719b3aaccc53e5ab3309b05de5d7eabd9da6b9b1a340bfee369d',
    S/'score/records/A.json':'b0824af2df1ec5d494839679321e8c19f155513d524ded666c046f28cf252751',
    ROAD_CACHE/'manifest.json':'56a55466bdc2fc6dd35aabd1aa35d3240b2aa1825df576040912046f33a146d7',
    D/'init_eval/metrics.py':'0e8d8ffa0f201cca9fa6629be5eb541ee2f9165bbb805287859c032c48525f0e',
    D/'init_eval/road5.py':'7f14f24695baf5394b28cd357797abe256f56fa10c4b6bef7a0347c7363a4bd1'}
assert __debug__ and all(sha(p)==h for p,h in PINS.items())
assert not os.environ['CUDA_VISIBLE_DEVICES'] and len(os.sched_getaffinity(0))==1
sys.path.insert(0,str(B/'score'))

from fixed_pair import Arm,archive,history,TAGS
def frames(arm):
    """Only one candidate readout. 5K already has measured candidate rows."""
    if arm.step==5000:
        file=arm.root.parents[0]/'records'/arm.tag/'metrics.json'
        old=read(file)
        assert old['status']=='PASS' and old['fit'] is None and old['manifests'][1]==arm.manifest
        assert old['checkpoints'][1]==arm.checkpoint and old['order'][1]==arm.tag+'Raw'
        assert old['source']==sha(D/'init_eval/metrics.py')
        for x in old['rows']:
            item=dict(name=x['name'],raw=x['raw'],actor=x['actor'],pair=x['pair'],appearance_samples=x['n'],
                      mae=x['mae'][2],residual=x['residual'][2])
            if x['actor']!='static':
                item['n']=x['usable']
                if item['n']>=30:item.update(px=x['px'][2],failure=x['failure'][2],real_px=x['px'][0])
            yield item
        return
    motion=read(m.Z/'motion/index.json')['rows']
    for i in k.HELD:
        ims={}
        for j,c in enumerate(k.CAMS,1):
            key='holdout/physical/'+k.stem(i,c)+'.u8'
            path=k.G/'rgb'/key
            assert sha(path)==RGB[key]
            real=np.fromfile(path,dtype='B').reshape(640,960,3)[:,:,::-1].copy()
            raw=cv2.imread(str(arm.png(i,c)),cv2.IMREAD_COLOR)
            assert raw.shape==real.shape
            ims[j]=[reg.canvas(real),reg.canvas(raw)]
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256'])),allow_pickle=False) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                channels=list(zip(ims[1],ims[side]))
                err=np.stack([abs(m.sample(u,x)-m.sample(v,y)).mean(1) for u,v in channels],1)
                diff=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in channels],1)
                for t in np.unique(p[:,4]):
                    sel=p[:,4]==t
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(t),'static')
                    name=f'{i:03}_{pair}_{actor}'
                    item=dict(name=name,actor=actor,raw=i,pair=pair,appearance_samples=int(sel.sum()),
                              residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()[1],mae=mean(err[sel])[1])
                    if actor!='static':
                        z=m.shifts(ims,side,p,sel)
                        item['n']=z['samples']
                        if item['n']>=30:
                            real,a=z['estimates']
                            item.update(px=a['px'] if a['ok'] else None,real_px=real['px'] if real['ok'] else None,
                              failure=dict(f=reg.info(a['forward'])['why'],r=reg.info(a['reverse'])['why']))
                    yield item
def state(x):return 'rejected' if x is None else 'le2' if x<=2 else 'above2'
def project(arms,archive_data):
    # Join the prior raw RGB estimates by unit. Only beam-level joint support
    # needs the individual ray buffers, which are read once for all three arms.
    candidate={row['name']:row for row in frames(arms[2])}
    old=archive_data['rows']+archive_data['static_rows']
    assert len(old)==len(candidate)==127
    banks=[{},{}];out=[[],[]];static=[[],[]]
    for b in old:
        r=candidate[b['name']]
        assert all(r[t]==b[t] for t in ('name','actor','raw','pair','appearance_samples'))
        if r['actor']!='static':
            assert r['n']==b['n']==FIXED[r['name']]['usable']
        if 'px' in r:
            assert b['real_px']==r['real_px']
            joint=prior.rays(FIXED[r['name']],arms)
        for idx in range(2):
            row=dict(r,mae=[b['mae'][idx],r['mae']],residual=[b['residual'][idx],r['residual']])
            if r['actor']=='static':
                static[idx].append(row)
                continue
            if 'px' in r:
                px=[b['px'][idx],r['px']]
                fields={k:v if k in ('ref','core') else v[...,[idx,2]] for k,v in joint.items()}
                banks[idx][r['name']]=fields
                stats=prior.stats(fields)
                assert stats['n']==r['n']
                for key in ('covered','good','id_ok'):assert stats[key][0]==b[key][idx]
                row.update(px=px,status=[state(x) for x in px],failure=[b['failure'][idx],r['failure']],
                    **{key:stats[key] for key in ('covered','good','paired','joint','id_ok')},
                    joint_mae_m=stats['mae'],solo_mae_m=stats['solo'],solo_n=stats['solo_n'])
            out[idx].append(row)
    for j in (0,1):assert len(out[j])==54 and len(static[j])==73 and len(banks[j])==48
    return list(zip(out,banks,static))
def appearance(rows):
    return dict(units=len(rows),mae=mean([u['mae'] for u in rows]),residual=mean([u['residual'] for u in rows]))
def agg(rows,bank):
    g=appearance(rows)
    rr=[r for r in rows if 'px' in r]
    g['eligible']=len(rr)
    if not rr:return g
    a=np.array([r['px'] for r in rr],float)
    shared=np.isfinite(a).all(1)
    success=np.isfinite(a);limited=a<=2.
    why=[Counter(),Counter()]
    for r in rr:
        for j,p in enumerate(r['failure']):
            why[j].update(set(p['f']+p['r']))
    tr={f'{i}->{j}':sum(r['status']==[i,j] for r in rr)
        for i in ['rejected','above2','le2'] for j in ['rejected','above2','le2']}
    assert sum(tr.values())==len(rr)
    g.update(common=int(shared.sum()),px_mean=mean(a[shared]),px_p95=np.percentile(a[shared],95,axis=0).tolist() if shared.any() else None,
        success=success.sum(0).tolist(),le2=limited.sum(0).tolist(),success_change=tally(success),le2_change=tally(limited),
        status_change=tr,failures=[dict(sorted(v.items())) for v in why])
    fields=zscore.join([bank[r['name']] for r in rr])
    stats=prior.stats(fields)
    alt=zscore.stats(fields,1)
    z=fields['solo_z'][:,:,0,:]
    use=fields['solo_alpha'][:,:,0,:]>=.5
    close=(use&(np.abs(z-fields['ref'][:,:,None])<=.15+.025*fields['ref'][:,:,None])).all(1)
    g.update(rays=stats['n'],covered=stats['covered'],good=stats['good'],id_ok=stats['id_ok'],
        depth_change=stats['paired'],joint=stats['joint'],joint_mae_m=stats['mae'],joint_p90_m=stats['p90'],
        signed_bias_m=stats['bias'],depth_disagreement_m=stats['gap'],camera=stats['camera'],
        solo_n=stats['solo_n'],solo_mae_m=stats['solo'],solo_covered=use.all(1).sum(0).tolist(),
        solo_good=close.sum(0).tolist(),alt_good=alt['good'])
    rates=np.array([np.array(r['good'])/r['n'] for r in rr])
    g.update(rate_by_unit=mean(rates),rate_by_actor=mean([mean(rates[[x['actor']==t for x in rr]])
             for t in sorted({r['actor'] for r in rr})]))
    return g
def reveal(blocks):
    alpha,z,ref=map(np.concatenate,zip(*blocks))
    e=abs(z-ref[:,None])
    covered=alpha>=.5
    good=covered&(e<=.15+.025*ref[:,None])
    both=covered.all(1)
    return dict(n=len(ref),covered=covered.sum(0).tolist(),good=good.sum(0).tolist(),
                paired=tally(good),coverage_change=tally(covered),
                mae_m=[mean(e[covered[:,j],j]) for j in range(2)],
                joint=int(both.sum()),joint_mae_m=mean(e[both]))
def roads(arms):
    targets={(r['raw'],r['camera']):r for r in read(ROAD_CACHE/'manifest.json')['refs']}
    d.METHODS=tuple(a.tag for a in arms)
    grids=d.grids(d.load_meta())
    parts={n:{} for n in d.LAYERS}
    blocks={t:[] for t in road.GROUPS}
    rows=[];weak=[]
    assert len(d.PAIRS)==len(targets)==13
    for i,j in d.PAIRS:
        c=d.CAM[j];r=targets[i,c];group=road.group(i,j)
        assert group==r['group']
        fields=[road.maps(a.root,i,j,a.info) for a in arms]
        ref=grids[i,j]['native'];x,y=ref['x'],ref['y']
        for layer,(depth,al) in d.LAYERS.items():
            opacity=np.stack([u[al][y,x] for u in fields],1)
            dz=np.stack([u[depth][y,x] for u in fields],1)-ref['z'][:,None]
            parts[layer][i,j]=dict(ref,a=opacity,dz=dz)
        path=ROAD_CACHE/(k.stem(i,c)+'.npz')
        assert sha(path)==r['sha']
        with np.load(path,allow_pickle=False) as f:
            core,new,z1=[f[key] for key in ('core','new','z1')]
        alpha,z=[road.cells(fields,name,core) for name in ('delete_alpha','delete_z')]
        pooled=alpha.mean(-1).T
        pred=((alpha*z).sum(-1)/np.maximum(alpha.sum(-1),1e-12)).T
        assert len(new)==core.sum()==len(pred)
        b=(pooled[new],pred[new],z1[new])
        blocks[group].append(b)
        weak.append(pooled<.1)
        rows.append(dict(raw=i,camera=c,group=group,core=int(core.sum()),
                         weak=weak[-1].sum(0).tolist(),**reveal([b])))
        del fields
    weak=np.concatenate(weak)
    out=dict(core=len(weak),weak=weak.sum(0).tolist(),weak_change=tally(weak),
             deleted=reveal([b for v in blocks.values() for b in v]),
             deleted_groups={g:reveal(v) for g,v in blocks.items()},rows=rows)
    for layer,v in parts.items():
        u=d.summarize(v,False)['inside_both']
        fields=[u['by_method'][a.tag] for a in arms]
        out[layer]=dict(n=u['n'],covered=[x['covered'] for x in fields],
            good=[x['both_ok'] for x in fields],joint=u['intersection'],paired=u['paired'],
            **{k:[x[k] for x in fields] for k in ('disagreement_m','p95_m','joint_camera_mae_m')})
    return out

def report(pair,prior_data,index,projected):
    rows,bank,fixed=projected
    names=['all','LF','FR','without_a19',*sorted({q['actor'] for q in rows})]
    groups={name:agg([q for q in rows if name in ('all',q['actor'],q['pair'])
                or name=='without_a19' and q['actor']!='a19'],bank) for name in names}
    static={t:appearance([q for q in fixed if t in ('all',q['pair'])]) for t in names[:3]}
    rd=roads(pair)
    assert rd['deleted']['n']==33607 and groups['all']['rays']==6359
    for name,g in groups.items():
        old=prior_data['groups'][name]
        for key in ('rays','units','eligible'):assert g[key]==old[key]
        for key in ('covered','good','le2','success','mae','residual'):assert g[key][0]==old[key][index]
    for name in ('visible','static','delete','deleted'):
        for key in ('good','covered'):assert rd[name][key][0]==prior_data['road'][name][key][index]
    return dict(order=[a.tag for a in pair],inputs=[a.manifest for a in pair],checkpoints=[a.checkpoint for a in pair],
                groups=groups,static=static,road=rd,rows=rows,static_rows=fixed)
def run(tag,check):
    z,l=history(tag)
    trial=l if check else Arm(tag)
    arms=[z,l,trial]
    assert z.info['plan']==l.info['plan']==trial.info['plan']
    for a in arms:
        assert set(a.info['rays'])==set(k.RAYS) and a.info['ray_index']==sha(k.REF/'index.json')
        assert set(a.info['depth'])=={k.stem(i,c)+'.npz' for i,c in k.ROAD}
    past,pin=archive(tag,'stage_geometry')
    assert past['scorer']==sha(reg.__file__)
    js=project(arms,past)
    primary=report([l,trial],past,1,js[1])
    alt=report([z,trial],past,0,js[0])
    checks=dict(history_sha256=pin,status='PASS')
    if check:
        for name in ('groups','rows','static','static_rows','road'):
            assert alt[name]==past[name],name
        assert primary['groups']['all']['success_change']['gain']==0
        assert primary['road']['deleted']['paired']['lost']==0
        print('CHECK',tag,'historical pair exact, repeated-arm change zero')
        return
    if trial.step==5000:
        score=read(B/'score/records/V05.json')
        assert score['reference']=='L05' and score['checkpoint']==trial.checkpoint
        for k1 in ('covered','good','success','le2'):
            assert primary['groups']['all'][k1][1]==score['groups']['all'][k1]
        for k1 in ('covered','good'):
            assert primary['road']['deleted'][k1][1]==score['road']['deleted']['new'][k1]
        checks['score']=sha(B/'score/records/V05.json')
    for a in arms:assert a.manifest==sha(a.root/'manifest.json')
    result=dict(primary,status='PASS',source=sha(__file__),scorer=sha(reg.__file__),
                helper=sha(B/'score/fixed_pair.py'),references={str(q):v for q,v in PINS.items()},
                checks=checks,vs_z=alt,notes=past['notes']+[
                'Primary is V versus matched L. vs_z is V versus original Z. Each comparison uses its own joint success and depth intersection.',
                'Frozen L and Z RGB scores reused. Raw ray arrays and road buffers are needed to form new pairwise intersections.'])
    p=B/f'stage_geometry_{tag}.json'
    k.save(p,result)
    print('PASS',p,sha(p),primary['groups']['all']['success'],primary['road']['deleted']['good'])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',nargs='?',choices=TAGS,default='V05')
    ap.add_argument('--check',action='store_true',help='Read-only historical controls, never publishes results')
    args=ap.parse_args()
    run(args.tag,args.check)
