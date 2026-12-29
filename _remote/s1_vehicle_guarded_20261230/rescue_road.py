"""Decompose changes on the existing Z-corrected a3 reveal witnesses only.
Run with hyporender-cpu/bin/python -Bu rescue_road.py V05 or V10.
No checkpoints, CUDA, training or new supervision. Appends a write-once report.
"""
from stage_geometry import (os,sys,Path,np,cv2,k,d,road,sha,read,Arm,history,archive,B,J,ROAD_CACHE,TAGS)
import argparse,itertools,hashlib,json
from PIL import Image,ImageDraw,ImageFont
assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and len(os.sched_getaffinity(0))==1
assert sha(B/'score/fixed_pair.py')=='c063669ad88ba5540f58ce32797b102bcfefd4d8041c9ce83a4a0cca28b3b11e'
names=('low','off','hit')
def count(a):return int(a.sum())
def pair(a):return a.sum(0).tolist()
def quant(a):
    return np.quantile(a,[.05,.5,.95],axis=0).tolist() if len(a) else None
def stack(rows):return {key:np.concatenate([q[key] for q in rows]) for key in rows[0]}
def extract(i,j,arms,token):
    c=d.CAM[j]
    filename=k.stem(i,c)+'.npz'
    path=ROAD_CACHE/filename
    p=d.H/f'pre/{i:03}_{j}.npz'
    assert sha(path)==token['sha'] and sha(p)==d.PRE['views'][f'{i:03}_{j}']['sha']
    with np.load(path,allow_pickle=False) as f:core,new,z1=[f[key] for key in ('core','new','z1')]
    with np.load(p,allow_pickle=False) as f:
        mask=(f['o']==4)&np.isin(f['sem'],range(13,19))&f['valid']
        pavement=(f['sem']==0)&f['valid']
    assert np.array_equal(core,cv2.erode(mask.astype('B'),np.ones((5,5),'B'))>0)
    assert token['group']==road.group(i,j)
    m=np.zeros_like(core)
    m[core]=new
    y,x=np.nonzero(m)
    def dist(ind):return cv2.distanceTransform(ind.astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[m]
    fields=[road.maps(a.root,i,j,a.info) for a in arms]
    def child(key):return road.cells(fields,key,m).transpose(1,0,2)
    def layer(al,dep):
        alpha=child(al)
        z=(alpha*child(dep)).sum(-1)/np.maximum(alpha.sum(-1),1e-12)
        return alpha.mean(-1),z
    a,z=layer('delete_alpha','delete_z')
    st,sz=layer('static_alpha','static_z')
    ad=abs(child('delete_alpha')-child('static_alpha')).max(-1)
    zd=abs(child('delete_z')-child('static_z')).max(-1)
    assert len(a)==count(new)
    ref=z1[new,None]
    ok=abs(z-ref)<=.15+.025*ref
    hit=(a>=.5)&ok
    static_hit=(st>=.5)&(abs(sz-ref)<=.15+.025*ref)
    state=(a>=.5).astype('B')+hit.astype('B')
    # d_out measures the apparent a3 boundary. Image cropping is a separate distance.
    data=dict(a=a,z=z,st=st,ad=ad,zd=zd,static_hit=static_hit,ref=ref,
              state=state,x=x,y=y,d_out=dist(mask),d_pave=dist(~pavement),
              d_img=np.minimum.reduce([x,479-x,y,319-y]),full=child('alpha').mean(-1))
    return data,mask
def summary(v):
    s=v['state']
    tab=np.bincount(3*s[:,0]+s[:,1],minlength=9).reshape(3,3)
    low,off,hit=tab
    c=s>0;g=s==2
    loss=c[:,0]&~c[:,1];gain=~c[:,0]&c[:,1]
    common=c.all(1)
    delta_c=int(low[2]-hit[0])
    delta_d=int(off[2]-hit[1])
    assert delta_c+delta_d==count(g[:,1])-count(g[:,0])
    out=dict(n=len(s),covered=pair(c),good=pair(g),transition=tab.tolist(),
             coverage_lost=count(loss),coverage_gained=count(gain),
             good_net=int(delta_c+delta_d),good_net_coverage=delta_c,good_net_joint_depth=delta_d,
             common=count(common),common_mae_m=abs(v['z']-v['ref'])[common].mean(0).tolist() if common.any() else None,
             static_covered=pair(v['st']>=.5),static_good=pair(v['static_hit']),
             losses_also_static=count(loss&(v['st'][:,0]>=.5)&(v['st'][:,1]<.5)),
             changed_alpha_native=pair(v['ad']>0),changed_depth_native=pair(v['zd']>0),
             loss_changed_alpha_native=pair((v['ad']>0)[loss]),loss_changed_depth_native=pair((v['zd']>0)[loss]),
             loss_alpha_q=quant(v['a'][loss]),loss_d_car_q=quant(v['d_out'][loss]),
             loss_d_pave_q=quant(v['d_pave'][loss]),loss_d_image_q=quant(v['d_img'][loss]),
             loss_full_alpha_ge50=pair((v['full']>=.5)[loss]),loss_trial_alpha_lt10=count(loss&(v['a'][:,1]<.1)))
    return out
def stratify(v):
    z=v['a'][:,0]
    base=z>=.5
    loss=base&(v['a'][:,1]<.5)
    def binby(x,bounds):
        out=[]
        for a,b in zip(bounds,bounds[1:]):
            mask=(x>=a)&(x<b)
            n=count(mask&base);l=count(mask&loss)
            out.append(dict(lo=a,hi=b,n=count(mask),base_covered=n,lost=l,lost_per_base=l/n if n else None,
                            gained=count(mask&~base&(v['a'][:,1]>=.5))))
        assert sum(r['n'] for r in out)==len(z)
        assert sum(r['lost'] for r in out)==count(loss)
        return out
    s=dict(base_alpha=binby(z,[0,.1,.5,.6,.7,.8,.9,1.001]),
           car_boundary_px=binby(v['d_out'],[0,8,16,32,999]),
           visible_pavement_px=binby(v['d_pave'],[0,8,16,32,999]),
           image_boundary_px=binby(v['d_img'],[0,8,16,32,999]))
    def bbox(x):return [int(a) for a in [min(x[0]),min(x[1]),max(x[0]),max(x[1])]]
    return dict(s,loss_bbox_inclusive=bbox([v[t][loss] for t in ('x','y')]) if loss.any() else None,
                loss_ref_m_q=quant(v['ref'][loss,0]),
                net_coverage_at_alpha={str(t):count(v['a'][:,1]>=t)-count(v['a'][:,0]>=t) for t in (.1,.25,.4,.5,.6,.75)})
def persistence(data):
    keys=sorted([(i,j) for i,j in data if i in d.LATE])
    out=[]
    for (i,j),(p,q) in itertools.combinations(keys,2):
        def reference(i,j):
            v=data[i,j]
            loss=(v['state'][:,0]>0)&(v['state'][:,1]==0)
            loc=v['y']*480+v['x']
            t=np.array(d.V[i,d.CAM[j]]['T_source_world_from_camera'])
            return set(loc),set(loc[loss]),t
        a,b,t=reference(i,j);x,y,u=reference(p,q)
        out.append(dict(raws=[i,p],common=len(a&x),loss_overlap=len(b&y),loss_union=len(b|y),
                         unwarped_loss_iou=len(b&y)/len(b|y) if b|y else None,
                         camera_translation_m=float(np.linalg.norm(t[:3,3]-u[:3,3])),
                         camera_rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(t[:3,:3].T@u[:3,:3])-1)/2,-1,1))))))
    return out
def write_once(path,b):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        assert path.read_bytes()==b,path
    else:
        with path.open('xb') as f:f.write(b)
    assert sha(path)==hashlib.sha256(b).hexdigest()
    return dict(path=str(path),sha256=sha(path),bytes=len(b))
def panel(i,j,v,mask,arms):
    from stage_geometry import RGB
    from io import BytesIO
    cam=d.CAM[j]
    stem=k.stem(i,cam)
    key='holdout/physical/'+stem+'.u8'
    p=k.G/'rgb'/key
    assert sha(p)==RGB[key]
    gt=np.fromfile(p,'B').reshape(640,960,3)
    s=summary(v)
    yy,xx=np.nonzero(mask)
    # Fixed framing for the same physical view across stages.
    width=int(min(480,max(218,xx.max()-xx.min()+47,3*(yy.max()-yy.min()+19))))
    height=int(round(width/3.15))
    x0=int(np.clip((xx.max()+xx.min()-width)//2,0,480-width))
    y0=int(np.clip((yy.max()+yy.min()-height)//2,0,320-height))
    box=(x0,y0,x0+width,y0+height)
    w,h=620,round(620*height/width)
    bg=(12,20,32);ink=(243,246,251);hint=(167,188,207);teal=(75,216,199)
    board=Image.new('RGB',(1312,3*(h+46)+157),bg)
    draw=ImageDraw.Draw(board)
    def text(x,y,txt,size=17,col=ink,bold=False):
        path='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf'
        f=ImageFont.truetype(path,size)
        draw.text((x,y),txt,font=f,fill=col)
        return draw.textlength(txt,font=f)
    def paste(a,row,col,label,scale=2,points=False):
        x=24+644*col;y=81+(h+46)*row
        length=text(x,y,label,17,ink,True)
        assert length<w
        tgt=Image.fromarray(a).crop(tuple(q*scale for q in box))
        board.paste(tgt.resize((w,h),Image.Resampling.NEAREST if points else Image.Resampling.LANCZOS),(x,y+27))
    text(24,13,'a3 removal    /    raw%03d    /    %s'%(i,'Front right' if j==3 else 'Front'),24,ink,True)
    cb='Native RGB' if arms[0].step==5000 else 'Fixed H15 color response on both exports'
    text(24,49,f"{s['n']:,} fixed road witnesses    |    {cb}    |    Coverage threshold 0.50",16,hint)
    tag=[a.tag for a in arms]
    paste(gt,0,0,'Recorded view before removal')
    base=np.asarray(Image.fromarray(gt).resize((480,320),Image.Resampling.BILINEAR))
    base=np.repeat((base.mean(2)*.37).astype('B')[:,:,None],3,2)
    borders=cv2.morphologyEx(mask.astype('B'),cv2.MORPH_GRADIENT,np.ones((2,2),'B'))>0
    base[borders]=[217,228,235]
    lost=(v['state'][:,0]>0)&(v['state'][:,1]==0)
    gain=(v['state'][:,0]==0)&(v['state'][:,1]>0)
    same=(v['state']>0).all(1)
    weak=(v['state']==0).all(1)
    palette=[((255,100,69),'Lost',lost),(teal,'Gained',gain),((94,143,223),'Both covered',same),((103,97,125),'Both low',weak)]
    for color,desc,sel in palette:base[v['y'][sel],v['x'][sel]]=color
    paste(base,0,1,'Coverage change    /    '+tag[0]+' to '+tag[1],1,True)
    for t,a in enumerate(arms):
        with np.load(a.root/'depth'/(stem+'.npz'),allow_pickle=False) as f:
            rgb=f['delete_rgb']
            opacity=np.rint(np.clip(f['static_alpha'],0,1)*255).astype('B')
        paste(rgb,1,t,f"{a.tag}    /    After removal    /    {s['good'][t]:,} depth hits")
        paste(np.repeat(opacity[:,:,None],3,2),2,t,
              f"{a.tag}    /    Static opacity    /    {s['static_covered'][t]:,} covered")
    x=24;y=board.height-69
    for color,desc,sel in palette:
        draw.rectangle([x,y+3,x+16,y+19],fill=color)
        x+=int(text(x+26,y,f'{desc}   {count(sel):,}',17,ink,True))+76
    assert x<1350
    text(24,y+33,'White outline marks the original vehicle. Static opacity runs from black (0) to white (1). Counts use the full witness set.',16,hint)
    stream=BytesIO()
    board.save(stream,format='PNG',compress_level=7)
    with Image.open(stream) as check:check.verify()
    out=write_once(J/'figures'/f'road_{arms[1].tag}_{stem}.png',stream.getvalue())
    return dict(out,raw=i,camera=cam,shape=list(board.size),crop_xyxy_480=box,recorded_rgb_sha=sha(p))
def select(v,i,j):
    return {k:x[:,[i,j]] if x.ndim==2 and x.shape[1]==3 else x for k,x in v.items()}
def recovery(state):
    # Preserve all cells in an exhaustive 2x2x2 cross-tab, separately for each endpoint.
    result={}
    for label,mask in [('covered',state>0),('good',state==2)]:
        z,l,trial=mask.T
        old_loss=z&~l;old_gain=~z&l
        result[label]=dict(old_loss=count(old_loss),recovered=count(old_loss&trial),new_loss=count(z&l&~trial),
                           old_gain=count(old_gain),retained_gain=count(old_gain&trial),novel_gain=count(~z&~l&trial),
                           table=np.bincount(4*z.astype('B')+2*l.astype('B')+trial.astype('B'),minlength=8).reshape(2,2,2).tolist())
        assert np.asarray(result[label]['table']).sum()==len(state)
    return result
def main(tag,check):
    z,l=history(tag)
    old,pin=archive(tag,'rescue_road')
    arms=[l,Arm(tag)] if not check else [z,l]
    assert arms[0].info['plan']==arms[1].info['plan']
    orders=[a.tag for a in arms]
    refs={(r['raw'],r['camera']):r for r in read(ROAD_CACHE/'manifest.json')['refs']}
    masks={};rows=[];data={};state={};orig={}
    for i,j in d.PAIRS:
        c=d.CAM[j];r=refs[i,c]
        raw,mask=extract(i,j,arms if check else [z,*arms],r)
        v=raw if check else select(raw,1,2)
        data[i,j]=v;masks[i,j]=mask;state[i,j]=raw['state']
        orig[i,j]=raw if check else select(raw,0,2)
        rows.append(dict(raw=i,camera=c,group=r['group'],prep=d.PRE['views'][f'{i:03}_{j}']['sha'],**summary(v)))
    groups={}
    for name in ['all',*road.GROUPS]:
        v=stack([data[i,j] for i,j in d.PAIRS if name=='all' or road.group(i,j)==name])
        g=summary(v)
        groups[name]=dict(g,strata=stratify(v))
        if name=='late':
            assert np.all(v['d_img']==319-v['y'])
            a=v['a']
            loss=(a[:,0]>=.5)&(a[:,1]<.5)
            strata=[]
            for lo,hi in zip([.5,.6,.7,.8],[.6,.7,.8,1.001]):
                for t,b in ((0,16),(16,32),(32,320)):
                    region=(v['d_img']>=t)&(v['d_img']<b)&(a[:,0]>=lo)&(a[:,0]<hi)
                    strata.append(dict(alpha=[lo,hi],bottom_px=[t,b],n=count(region),lost=count(region&loss)))
            groups[name]['bottom_by_alpha']=strata
    assert len(data)==13 and groups['all']['n']==33607
    assert [groups[g]['n'] for g in ['front','right','late']]==[4877,8838,19892]
    if check:
        # OpenCV's Euclidean distance transform is float32 and CPU-specific.
        # Absolute tolerance applies only to distances in the diagnostic notes.
        def compare(a,b):
            if a==b:return
            if isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):compare(x,y)
                return
            assert isinstance(a,dict) and a.keys()==b.keys()
            for key in a:
                if key in ('loss_d_car_q','loss_d_pave_q') and a[key]!=b[key]:
                    np.testing.assert_allclose(a[key],b[key],atol=1.e-5,rtol=0.)
                else:compare(a[key],b[key])
        compare(old['groups'],groups)
        compare(old['rows'],rows)
        triple=stack(list(data.values()))['state'][:,[0,1,1]]
        for v in recovery(triple).values():
            assert v['recovered']==v['new_loss']==v['novel_gain']==0
            assert v['retained_gain']==v['old_gain']
        print('CHECK',tag,'historical decomposition and L duplicate recovery verified')
        return
    stage=B/f'stage_geometry_{tag}.json'
    scored=sha(stage)
    ref=read(stage)
    assert ref['order']==orders and ref['inputs']==[a.manifest for a in arms]
    assert ref['source']==sha(B/'stage_geometry.py')
    rd=ref['road'];assert len(rows)==len(rd['rows'])
    for result,reference in [(groups['all'],rd['deleted']),*zip(rows,rd['rows']),
                              *[(groups[t],rd['deleted_groups'][t]) for t in road.GROUPS]]:
        for key in ['n','covered','good','raw','camera']:
            if key in reference:assert result[key]==reference[key],key
        assert result['coverage_lost']==reference['coverage_change']['lost']
        assert result['coverage_gained']==reference['coverage_change']['gain']
        assert result['common']==reference['joint']
        if result['common']:assert np.allclose(result['common_mae_m'],reference['joint_mae_m'],rtol=0,atol=1.e-12)
    alt={};triples={}
    for group in groups:
        members=[idx for idx in d.PAIRS if group=='all' or road.group(*idx)==group]
        alt[group]=summary(stack([orig[idx] for idx in members]))
        triples[group]=recovery(np.concatenate([state[idx] for idx in members]))
        other=ref['vs_z']['road']
        pair_ref=other['deleted'] if group=='all' else other['deleted_groups'][group]
        for key in ('covered','good'):
            assert alt[group][key]==pair_ref[key]
            assert groups[group][key][0]==old['groups'][group][key][1]
            base=old['groups'][group]
            assert triples[group][key]['old_loss']==(base['coverage_lost'] if key=='covered' else sum(base['transition'][2][:2]))
    # Show fixed diagnostic views, independently of the sign of the result at later stages.
    figs=[panel(i,j,data[i,j],masks[i,j],arms) for i,j in [(119,3),(79,1)]]
    out=dict(status='PASS',order=orders,source=sha(__file__),geometry_scorer=sha(B/'stage_geometry.py'),
             witnesses=sha(ROAD_CACHE/'manifest.json'),stage_geometry=scored,
             inputs=[a.manifest for a in arms],checkpoints=[a.checkpoint for a in arms],
             total_gaussians={key:[a.info[key] for a in arms] for key in ('static_points','dynamic_points')},
             states=names,groups=groups,rows=rows,late_pair_repetition=persistence(data),figures=figs,
             vs_z=dict(order=[z.tag,tag],groups=alt),prior=pin,
             recovery=dict(order=[z.tag,l.tag,tag],groups=triples),definitions=[
             'Primary L to V. The recovery table uses Z,L,V dimensions in that order, with 0 absent and 1 present. old_loss denotes Z to L losses and recovered counts those now present in V. new_loss denotes cells lost despite both baselines passing.',
             'Rows are fixed Z-corrected repeated training road witnesses in the eroded a3 mask. They proxy hidden road and do not measure post-removal RGB truth.',
             'Same 480x320 cells, mean alpha and alpha-weighted depth over each 2x2 native block. Low means alpha below 0.50. Off means covered with error above 0.15 m plus 2.5 percent of reference depth. Hit means covered and within tolerance.',
             'Transition matrix rows are baseline states and columns are trial states. Good net equals low to hit minus hit to low, plus off to hit minus hit to off. The latter uses only jointly covered cells.',
             'Quantiles 5, 50, 95 percent. Bins include their lower bound only. Lost rates divide by baseline coverage in each bin. Alternative alpha thresholds are sensitivity checks only.',
             'Euclidean pixel distances at 480x320 to the first pixel outside the original a3 mask and to visible semantic road. The true curb behind a3 is unknown. Image border distance is separate.',
             'changed_alpha_native and changed_depth_native count cells with a nonzero difference between independent static-only and after-removal renders at any of four native samples within each arm. The loss_ prefix restricts this comparison to cells losing coverage.',
             'Scene-wide point counts give no local density or pruning history. late_pair_repetition uses camera source poses and same-pixel loss overlap without warping. No reweighting or exclusions.',
             'Figures show fixed raw119 front right and raw079 front. At 5K the deletion RGB is native. At later stages only the displayed deletion RGB uses the archived H15 response. All scores use linear depth and opacity buffers.'])
    dest=B/f'rescue_road_{tag}.json'
    k.save(dest,out)
    print(dest,sha(dest))
    print(json.dumps(dict(figures=figs,counts=out['total_gaussians'],transition=groups['all']['transition'],stage=scored)))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',choices=TAGS)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    main(a.tag,a.check)

