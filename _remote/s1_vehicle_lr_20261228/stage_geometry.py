"""Matched native Zxx versus Lxx scoring. CPU-only. Example:
nice -n 15 /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu stage_geometry.py L05
Use --check to validate both historical Z05 and Z10 without writing outputs.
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
STAGES=read(S/'stage_geometry.json')
ANCHOR=read(S/'score/records/A.json')
TAGS=['L05','L10','L15','L20','L25']
class Capture:
    def __init__(self,tag):
        self.tag=tag
        self.step=int(tag[1:])*1000
        assert self.step in STAGES['steps']
        self.col=STAGES['steps'].index(self.step)
        base=k.JOB/'coord/eval/Z05' if self.step==5000 else k.JOB/f'scale_z/{self.step}/eval'
        self.root=base if tag[0]=='Z' else J/'score'/tag
        self.manifest=sha(self.root/'manifest.json')
        rec=self.info=read(self.root/'manifest.json')
        assert rec['tag'] in (tag,str(self.step),'Z'+tag[1:])
        assert rec['step']==self.step and rec['status']=='PASS' and rec.get('formal',True)
        assert rec['optimizer_updates']==0 and rec['views']==117 and rec['resolution']==[960,640]
        assert rec['held']==k.HELD and set(rec['files'])=={k.stem(i,c)+'.png' for i,c in k.STAGES}
        assert set(rec['depth'])=={k.stem(i,c)+'.npz' for i,c in k.ROAD}
        assert set(rec['rays'])==set(k.RAYS) and rec['ray_index']==sha(k.REF/'index.json')
        self.checkpoint=rec['checkpoint']
        assert len(self.checkpoint)==64
        if tag[0]=='Z':
            assert self.manifest==STAGES['inputs'][self.col]
            assert self.checkpoint==read(S/f'track_{self.step}.json')['checkpoint']
        else:
            assert self.checkpoint!=read(S/f'track_{self.step}.json')['checkpoint']
            path=Path(rec['checkpoint_path'])
            assert path.is_relative_to(J) and path.name==f'complete_{self.step:06d}.pt'
            assert read(path.with_suffix('.pt.json'))['sha256']==self.checkpoint
    def path(self,name):
        p=self.root/'rays'/name
        assert sha(p)==self.info['rays'][name]
        return p
    def image(self,i,c):
        name=k.stem(i,c)+'.png'
        path=self.root/'pred'/name if self.step==5000 else self.root/name
        e=self.info['files'][name]
        assert (e['raw'],e['camera'])==(i,c) and sha(path)==e['native']
        img=cv2.imread(str(path),cv2.IMREAD_COLOR)
        assert img.shape==(640,960,3)
        return reg.canvas(img)
def pictures(i,arms):
    out={}
    for j,c in enumerate(k.CAMS,1):
        key='holdout/physical/'+k.stem(i,c)+'.u8'
        path=k.G/'rgb'/key
        assert sha(path)==RGB[key]
        real=np.fromfile(path,dtype='B').reshape(640,960,3)[:,:,::-1].copy()
        out[j]=[reg.canvas(real),*[t.image(i,c) for t in arms]]
    return out
def state(x):return 'rejected' if x is None else 'le2' if x<=2 else 'above2'
def project(arms):
    rows=[];bank={};static=[]
    motion=read(m.Z/'motion/index.json')['rows']
    # Use all holdout instants for static regions. Registration and depth share
    # the original fixed vehicle eligibility and beam masks.
    for i in k.HELD:
        ims=pictures(i,arms)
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
                    ref=prior.ORIGINAL[i,pair,actor]
                    assert ref['n']==int(sel.sum())
                    row=dict(name=name,actor=actor,raw=i,pair=pair,appearance_samples=int(sel.sum()),
                             residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()[1:],
                             mae=mean(err[sel])[1:])
                    if actor=='static':
                        static.append(row)
                        continue
                    z=m.shifts(ims,side,p,sel)
                    row['n']=z['samples']
                    assert row['n']==FIXED[name]['usable']
                    if row['n']>=30:
                        align=z['estimates']
                        px=[a['px'] if a['ok'] else None for a in align[1:]]
                        f=[dict(f=reg.info(a['forward'])['why'],r=reg.info(a['reverse'])['why']) for a in align[1:]]
                        fields=prior.rays(FIXED[name],arms)
                        bank[name]=fields
                        stats=prior.stats(fields)
                        assert stats['n']==row['n']
                        row.update(px=px,status=[state(x) for x in px],failure=f,real_px=align[0]['px'] if align[0]['ok'] else None,
                                   **{key:stats[key] for key in ('covered','good','paired','joint','id_ok')},
                                   joint_mae_m=stats['mae'],solo_mae_m=stats['solo'],solo_n=stats['solo_n'])
                    rows.append(row)
    assert len(rows)==54 and len(static)==73 and len(bank)==48
    return rows,bank,static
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
def verify(a,j,rows,groups,static,rd):
    col=a.col
    exact=0;diffs=[]
    def eq(x,y):
        nonlocal exact
        assert x==y,(a.tag,x,y)
        exact+=1
    def same(x,y):
        if x is None or y is None:return eq(x,y)
        diff=abs(x-y)
        assert diff<1.e-6,(a.tag,x,y)
        diffs.append(diff)
    old={r['name']:r for r in STAGES['rows']}
    eq([q['name'] for q in rows],list(old))
    for q in rows:
        r=old[q['name']]
        eq(q['n'],r['n'])
        same(q['residual'][j],r['residual'][col])
        if q['n']>=30:
            for key in ('px','good','covered'):eq(q[key][j],r[key][col])
    eq(set(groups),set(STAGES['groups']))
    for name,g in groups.items():
        h=STAGES['groups'][name]
        for key in ('units','eligible','rays'):eq(g[key],h[key])
        for key in ('success','le2','covered','good'):eq(g[key][j],h[key][col])
        same(g['residual'][j],h['residual'][col])
    if a.step==5000:
        path=S/'score/records/A.json'
        eq(ANCHOR['checkpoint'],a.checkpoint)
        for name,g in static.items():
            h=ANCHOR['static'][name]
            eq(g['units'],h['units'])
            for key in ('mae','residual'):same(g[key][j],h[key])
        orig=ANCHOR['road']
        eq(rd['core'],orig['core'])
        eq(rd['weak'][j],orig['weak'])
        for name in d.LAYERS:
            eq(rd[name]['n'],orig[name]['n'])
            for key in ('covered','good'):eq(rd[name][key][j],orig[name][key])
        h=orig['deleted']['new']
        for key in ('covered','good'):eq(rd['deleted'][key][j],h[key])
        same(rd['deleted']['mae_m'][j],h['mae_m'])
        prior_road=orig['deleted_groups']
    else:
        path=D/f'scale_z/views/records/road_{a.step}.json'
        rr=read(path)
        eq(rr['checkpoint'],a.checkpoint)
        eq(rr['manifest_sha256'],a.manifest)
        for name in d.LAYERS:
            x=rr['visible']['primary'][name]['inside_both']
            h=x['by_method'][a.tag]
            eq(rd[name]['n'],x['n'])
            eq(rd[name]['covered'][j],h['covered'])
            eq(rd[name]['good'][j],h['both_ok'])
        prior_road={t:v['new'] for t,v in rr['dual_reference']['results']['trial'].items()}
    for t,h in prior_road.items():
        x=rd['deleted_groups'][t]
        eq(x['n'],h['n'])
        eq(x['covered'][j],h['alpha50'])
        eq(x['good'][j],h['pass_count'])
        same(x['mae_m'][j],h['mae_if_alpha50'])
    return dict(status='PASS',historical_road=sha(path),exact=exact,approx=len(diffs),max_error=max(diffs))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',choices=TAGS,nargs='?')
    ap.add_argument('--check',action='store_true',help='Replay historical Z05/Z10 without writing output')
    a=ap.parse_args()
    if bool(a.tag)==a.check:ap.error('supply a stage or --check')
    order=['Z05','Z10'] if a.check else ['Z'+a.tag[1:],a.tag]
    arms=[Capture(t) for t in order]
    assert arms[0].info['plan']==arms[1].info['plan']
    assert STAGES['scorer']==sha(reg.__file__)
    print('Captures verified',order)
    rows,bank,fixed=project(arms)
    names=['all','LF','FR','without_a19',*sorted({q['actor'] for q in rows})]
    groups={name:agg([q for q in rows if name in ('all',q['actor'],q['pair'])
                or name=='without_a19' and q['actor']!='a19'],bank) for name in names}
    static={t:appearance([q for q in fixed if t in ('all',q['pair'])]) for t in names[:3]}
    print('Vehicle and static scoring complete')
    rd=roads(arms)
    checks={b.tag:verify(b,j,rows,groups,static,rd) for j,b in enumerate(arms) if b.tag[0]=='Z'}
    for b in arms:assert b.manifest==sha(b.root/'manifest.json')
    assert rd['deleted']['n']==33607 and groups['all']['rays']==6359
    result=dict(order=order,status='PASS',source=sha(__file__),scorer=sha(reg.__file__),
        inputs=[b.manifest for b in arms],checkpoints=[b.checkpoint for b in arms],
        references={str(q):v for q,v in PINS.items()},checks=checks,groups=groups,static=static,
        road=rd,rows=rows,static_rows=fixed,notes=[
        '39 held times and 117 native views. Values in order. No test-time RGB fit.',
        '54 vehicle and 73 static units, weighted equally within a group. MAE uses raw camera differences. Residual subtracts the signed real-camera difference before taking absolute error.',
        'Registration on the fixed 832x480 crop of 832x555 bilinear RGB. Per unit, average the norms of the forward and reverse shifts. 48 fixed eligible units. Mean and P95 use jointly successful units. Failures count each reason once per unit and may overlap.',
        'Status transition counts include all eligible units. Gains and losses refer to the second method. le2 means successful with offset at most two pixels.',
        '6359 beam pairs independent of registration. Coverage requires alpha at least 0.5 in each view. Good requires errors within 0.15 m plus 2.5 percent of depth in both views. Solo denotes isolated vehicle depth.',
        'Camera order is front then side. Joint depth errors use common coverage. alt_good is the alternative pixel convention.',
        'Road layers use 890 originally visible stereo beams. Deleted uses world-Z corrected training-road witnesses inside the eroded a3 core, a proxy for hidden surface depth. Weak uses alpha below 0.1 across the entire core.'])
    data=json.dumps(result,allow_nan=False,indent=1)
    if not a.check:
        p=B/f'stage_geometry_{a.tag}.json'
        k.save(p,result)
        print(p,sha(p))
    print('PASS',checks,'bytes',len(data),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print({k:groups['all'][k] for k in ('success','le2','common','px_mean','good','residual')},rd['deleted'])
if __name__=='__main__':main()

