"""CPU full-depth sparse replay of the static layer, with and without a matched source.
No archived depth or opacity enters the forward pass. Compare the predictions only after compositing.
"""
from road_near import *
def splats(a,cam,pixels):
    p,K,rot=cam
    sd,q,op=[a[k] for k in ('sd','q','op')]
    v=np.flatnonzero((p[:,2]>.2)&(op>=1./255))
    f=K.diagonal()[:2]
    xy=p[v,:2]/p[v,2,None];screen=xy*f+K[:2,2]-.5
    lim=1.3*np.array([480,320])/f
    r=np.clip(xy,-lim,lim)
    radius=(sd[v].max(1)*f.max()/p[v,2])**2*(1.+(r*r).sum(1))+.3
    radius=np.sqrt(2.*np.maximum(0.,np.log(255.*op[v].astype('d')))*radius)+.001
    good=((screen+radius[:,None]>=pixels.min(0))&(screen-radius[:,None]<=pixels.max(0))).all(1)
    tree=cKDTree(pixels);ids=np.flatnonzero(good)
    # Radius bound excludes only sub-threshold rays. Retain exact pairwise support for all depths.
    out=[]
    for j in range(0,len(ids),4096):
        ix=ids[j:j+4096]
        lists=tree.query_ball_point(screen[ix],radius[ix],workers=1)
        nonempty=np.flatnonzero([len(v)>0 for v in lists])
        if not len(nonempty):continue
        lists=lists[nonempty];ix=ix[nonempty]
        w=v[ix];z=p[w,2]
        mat=rot.T@Rotation.from_quat(q[w][:,[1,2,3,0]]).as_matrix()*sd[w,None,:]
        J=np.concatenate((np.broadcast_to(np.eye(2),(len(ix),2,2)),-r[ix,:,None]),-1)*(f[None,:,None]/z[:,None,None])
        M=J@mat
        cov=M@M.transpose(0,2,1)+np.eye(2)*.3
        inverse=np.linalg.inv(cov)
        mid=.5*np.trace(cov,axis1=1,axis2=2)
        radius3=np.ceil(3.*np.sqrt(mid+np.sqrt(np.maximum(.1,mid**2-np.linalg.det(cov)))))
        tile_first=((screen[ix]-radius3[:,None])/16.).astype(int)
        tile_end=((screen[ix]+radius3[:,None]+15.)/16.).astype(int)
        ixs=np.repeat(np.arange(len(w)),[len(v) for v in lists]);beam=np.concatenate(lists)
        diff=pixels[beam]-screen[ix[ixs]]
        power=-.5*np.einsum('bi,bij,bj->b',diff,inverse[ixs],diff)
        alpha=np.minimum(.99,op[w[ixs]]*np.exp(power))
        good=alpha>=1./255
        tiled=((pixels[beam]//16>=tile_first[ixs])&(pixels[beam]//16<tile_end[ixs])).all(1)
        if good.any():out.append((w[ixs][good],beam[good],alpha[good],tiled[good]))
    h,ray,alpha,tiled=[np.concatenate(x) for x in zip(*out)]
    depth=p[h,2]
    order=np.lexsort((h,depth,ray))
    return tuple(x[order] for x in [h,ray,alpha,tiled,depth])
def evaluate(a,cam,part,special):
    p,K,rot=cam
    pixels=np.c_[part['x'],part['y']]
    h,ray,alpha,tiled,depth=splats(a,cam,pixels)
    family=a['lineage'][h]==special
    foreground=(depth<=10.)&(2*depth<=part['z'][ray])
    out={}
    for key,use in [('all',tiled),('unclipped',np.ones(len(h),bool)),('minus_family',tiled&~(foreground&family)),('minus_lineage',tiled&~family)]:
        b=ray[use];v=alpha[use];z=depth[use]
        count=np.bincount(b,minlength=len(pixels))
        lengths=np.r_[0,count.cumsum()]
        opacity=np.zeros(len(count));moment=np.zeros_like(opacity)
        for i,(lo,hi) in enumerate(zip(lengths,lengths[1:])):
            w=v[lo:hi];trans=np.cumprod(1.-w);lenvalid=(trans>=1.e-4).sum()
            if not lenvalid:continue
            coeff=np.r_[1.,trans[:lenvalid-1]]*w[:lenvalid]
            opacity[i]=coeff.sum()
            moment[i]=coeff@z[lo:lo+lenvalid]
        out[key]=(opacity,moment/np.maximum(opacity,1.e-6)-part['z'])
    chosen=family&tiled&foreground
    ids=np.unique(h[chosen])
    info=dict(n_contributors=len(ids),n_beyond_near=len(np.unique(h[family&tiled&~foreground])),
        optical_depth_range_m=np.percentile(p[ids,2],[0,50,100]).tolist() if len(ids) else [],
        born=np.percentile(a['birth'][ids],[0,50,100]).tolist() if len(ids) else [],
        age_counts={str(b):int((a['birth'][ids]==b).sum()) for b in np.unique(a['birth'][ids])})
    return out,info
def flags(view):
    return (view['a']>=.5)&(np.abs(view['dz'])<=.15+.025*view['z'][:,None])
def main():
    parts=inputs();data={};details={};checks={}
    for m,tag in enumerate(names):
        a,views,table,s=setup(tag);del table
        data[tag]={};details[tag]={};checks[tag]={}
        for (i,j),part in parts.items():
            key=f'{i:03}_{j}'
            values,info=evaluate(a,camera(tag,a,views,i,j),part,s['uid0'])
            checks[tag][key]={}
            for mode in ('all','unclipped'):
                alpha,err=values[mode]
                h=part['a'][:,m];r=part['dz'][:,m]
                hit=(alpha>=.5)&(abs(err)<=.15+.025*part['z'])
                stats=dict(flag_mismatch=int((hit!=flags(part)[:,m]).sum()),max_abs_alpha=float(abs(alpha-h).max()),
                           replay_mae_m=float(abs(err-r).mean()),max_abs_z_m=float(abs(err-r).max()))
                checks[tag][key][mode]=stats
            details[tag][key]=info
            print(tag,key,checks[tag][key]['all'],info['n_contributors'],info['n_beyond_near'],flush=True)
            data[tag][i,j]=values
        del a;gc.collect()
    def score(raws):
        out={};ref=[d.stack([parts[i,j] for i in raws]) for j in [1,3]]
        real=flags(ref[0])&flags(ref[1]);lost=real[:,0]&~real[:,1]
        joint=(ref[0]['a']>=.5).all(1)&(ref[1]['a']>=.5).all(1)
        for mode in ['all','unclipped','minus_family','minus_lineage']:
            items=[]
            for j in [1,3]:
                tmp=[]
                for i in raws:
                    arrays=[data[tag][i,j][mode] for tag in names]
                    al,dz=[np.stack(k,1) for k in zip(*arrays)]
                    tmp.append(dict(parts[i,j],a=al,dz=dz))
                items.append(d.stack(tmp))
            hit=flags(items[0])&flags(items[1]);same=[(v['a']>=.5).all(1) for v in items]
            out[mode]=dict(score=d.cross(*items),z05_recover_lost=int((hit[:,1]&lost).sum()),z05_gain=int((hit[:,1]&~real[:,1]).sum()),
                z05_loss=int((~hit[:,1]&real[:,1]).sum()),z05_fixed_mae_m=[float(abs(v['dz'][joint,1]).mean()) for v in items])
        return out
    result=dict(script=sha(__file__),sampling=sha(HERE/'road_near.py'),compare=sha(HERE/'road_near.json'),
       capture=sha(HERE.parent/'records/road.json'),checkpoints=q['checkpoints'],replay=checks,source=details,
       by_raw={str(i):score([i]) for i in d.FOUR},all890=score(d.FOUR),
       notes=['CPU-only static Gaussian projection without archived alpha, depth or RGB. Exact official cameras and beam pixels. Gaussian conics with 0.3 pixel variance, tile size 16, cap 0.99, lower limit 1/255 and transmittance cutoff 1e-4. Float64 approximates GPU pinhole rasterization.',
       'all = static replay, unclipped = ignore tile culling, minus_family = omit only near members of matched family on each beam, minus_lineage = omit same entire source across cameras (diagnostic only). No saved changes to Gaussians.',
       'Replay mismatches vs actual GPU are shown per view. Recovery counts against observed lost 165 beams on original 890 denominator. Fixed MAE uses original common coverage.'])
    print('SUMMARY',result['all890'],flush=True)
    with (HERE/'road_sparse.json').open('x') as f:json.dump(result,f,indent=1,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
