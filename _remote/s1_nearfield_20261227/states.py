"""CPU sparse projection of foreground static Gaussians, checked against joint CUDA weights.
Only use samples whose measured depth is > 50 m. No checkpoint modifications.
"""
from poses import *
HERE=Path(__file__).resolve().parent
JOB=W/HERE.name
def state(pack,h,label):
    uid=pack['unique_rows']['static']['uid'].numpy()
    lineage=pack['static'][14]['sgcm_lineage_v1']['lineage_ids'].numpy()
    xyz,sd,q,op=[pack['static'][k].detach().numpy() for k in (1,4,5,6)]
    print(label,len(uid),len(lineage),'next',pack['unique_rows']['static']['next_uid'], 'max',lineage.max())
    assert len(uid)==len(lineage)==len(xyz) and len(np.unique(uid))==len(uid)
    shape=pack['unique_rows']['static']
    np.savez(JOB/f'{label}.npz',uid=uid,lineage=lineage,xyz=xyz,sd=sd,q=q,op=op[:,0],next_uid=shape['next_uid'],generation=shape['generation'],digest=h,step=pack['step'],birth=pack['local']['static']['birth'].numpy(),blocked=pack['static'][14]['sgcm_lineage_v1']['clone_blocked'].numpy())

from scipy.special import expit
def layer(label,path):
    h=verify(path,15000)['sha256']
    with gzip.open(path,'rb') as f:
        pack=torch.load(f,map_location='cpu',weights_only=False)
    xyz,sd,q,opacity=[pack['static'][k].detach().numpy() for k in (1,4,5,6)]
    uid=pack['unique_rows']['static']['uid'].numpy()
    scale=np.loadtxt(R/'inputs/transform_matrix.txt')
    factor=np.linalg.norm(scale[:3,0])
    views={(r['raw'],r['camera']):r for r in read(read(R/'config_C.json')['front3_views'])}
    state(pack,h,label)
    chosen=set();out={}
    for_folder=JOB/'rays';for_folder.mkdir(exist_ok=True)

    for i in [39,44,49,54]:
        for j,cam in enumerate(['CAM_FRONT','CAM_FRONT_LEFT'],1):
            key=f'{i:03}_LF_a11_{j}.npz'
            with np.load(O/'ref'/key) as ref:
                valid=ref['valid'];p=np.floor(ref['uv'][valid]+.5)
                assert ref['z'][valid].min()>50
            with np.load(O/label/key) as f:
                gt=f['static'][valid,0]
                alpha=f['solo_alpha'][valid,0]
            v=views[i,cam]
            T=scale@v['T_source_world_from_camera'];T[:3,:3]/=factor
            k=np.diag([2.,2.,1])@v['K'];f=np.diag(k)[:2]
            t=(xyz-T[:3,3])@T[:3,:3]/factor
            sel=np.where((t[:,2]>.2)&(t[:,2]<45)&(opacity[:,0]>-5.55))[0]
            xy=t[sel,:2]/t[sel,2:]
            screen=xy*f+k[:2,2]-.5
            lim=1.3*np.array([480,320])/f
            d=np.clip(xy,-lim,lim)
            sig=np.exp(sd[sel])/factor
            extent=(4.2*sig.max(1)*f.max()*1.35/t[sel,2]+5)[:,None]
            keep=np.all((screen>p.min(0)-extent)&(screen<p.max(0)+extent),1)
            sel=sel[keep];screen=screen[keep];d=d[keep];sig=sig[keep]
            rot=Rotation.from_quat(q[sel][:,[1,2,3,0]]).as_matrix()
            mat=(T[:3,:3].T@rot)*sig[:,None,:]
            z=t[sel,2]
            J=np.concatenate([np.tile(np.eye(2),(len(sel),1,1)),-d[:,:,None]],-1)*(f[None,:,None]/z[:,None,None])
            L=J@mat
            cov=L@L.transpose(0,2,1)+np.eye(2)*.3
            inv=np.linalg.inv(cov)
            order=np.argsort(z);z=z[order];sel=sel[order];screen=screen[order];cov=cov[order];inv=inv[order]
            opacity_0=expit(opacity[sel,0])
            diff=p[None]-screen[:,None]
            weights=np.minimum(.99,opacity_0[:,None]*np.exp(-.5*np.einsum('kbi,kij,kbj->kb',diff,inv,diff)))
            weights[weights<1/255]=0
            trans=np.cumprod(1-weights,0)
            coef=weights*np.vstack([np.ones(len(p)),trans[:-1]])
            pred=coef.sum(0)
            hit=(weights.max(1)>0)&(z<=10)
            chosen.update(sel[hit].tolist())
            np.savez(for_folder/(key),uid=uid[sel[hit]],w=weights[hit].astype('f'),mass=coef[hit].mean(1),n=len(p),depth=z[hit],screen=screen[hit],sd_px=np.sqrt(np.linalg.eigvalsh(cov[hit])),cuda=gt)
            groups=np.array([coef[(z>l)&(z<=r)].sum(0).mean() for l,r in [(0,3),(3,10),(10,20),(20,45)]])
            ids=np.argsort(-coef.mean(1))[:5]
            tops=[dict(id=int(uid[sel[b]]),z_m=float(z[b]),mean=float(coef[b].mean()),opacity=float(opacity_0[b]),sd_px=np.sqrt(np.linalg.eigvalsh(cov[b])).tolist(),center=screen[b].tolist()) for b in ids if coef[b].sum()>0]
            covered=alpha>.99
            residual=np.abs(pred-gt)
            row=dict(rays=len(p),estimated=float(pred.mean()),cuda=float(gt.mean()),mae=float(residual.mean()),high_alpha=int(covered.sum()),opaque_mae=float(residual[covered].mean()) if covered.any() else None,bins=groups.tolist(),top=tops)
            out[key]=row
            print(label,key,np.round([row['cuda'],row['estimated'],row['mae'],*groups],4),[(v['id'],round(v['z_m'],2),round(v['mean'],4)) for v in tops[:3]],flush=True)
    use=np.array(sorted(chosen))
    pos=xyz[use]@np.linalg.inv(scale[:3,:3]).T+np.linalg.inv(scale)[:3,3]
    np.savez(JOB/'candidates.npz',uid=uid[use],world=pos,sigma=np.exp(sd[use])/factor)
    print('CANDIDATES',len(use),np.percentile(np.exp(sd[use]).max(1)/factor,[0,50,99,100]))
    return dict(sha=h,rows=out,candidates=len(use))
if __name__=='__main__':
    hi=G/'15k/job/formal_SH/complete_015000.pt'
    if len(sys.argv)==1:
        save(HERE/'observed.json',layer('H15',hi))
    else:
        for k in sys.argv[1:]:
            ck={'D02':D/'job/formal_R/complete_002000.pt','H15':hi,'H14':hi.parent/'rolling/step_014000.pt','D15':CONTROL,'D10':START,'D05':D/'job/formal_SH/complete_005000.pt'}[k]
            if k=='D02':
                h=sha(ck);assert h=='1163bcb483e9c8bf3c0768a505ad55768c0e69c0905071d8a9995821fc47d4ac'
            else:h=verify(ck)['sha256']
            with gzip.open(ck,'rb') as f:pack=torch.load(f,map_location='cpu',weights_only=False)
            state(pack,h,k);del pack

