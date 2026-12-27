"""CPU sparse projection of foreground static Gaussians, checked against joint CUDA weights.
Only use samples whose measured depth is > 50 m. No checkpoint modifications.
"""
from poses import *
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
    out={}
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
            groups=np.array([coef[(z>l)&(z<=r)].sum(0).mean() for l,r in [(0,3),(3,10),(10,20),(20,45)]])
            ids=np.argsort(-coef.mean(1))[:5]
            tops=[dict(id=int(uid[sel[b]]),z_m=float(z[b]),mean=float(coef[b].mean()),opacity=float(opacity_0[b]),sd_px=np.sqrt(np.linalg.eigvalsh(cov[b])).tolist(),center=screen[b].tolist()) for b in ids if coef[b].sum()>0]
            covered=alpha>.99
            residual=np.abs(pred-gt)
            row=dict(rays=len(p),estimated=float(pred.mean()),cuda=float(gt.mean()),mae=float(residual.mean()),high_alpha=int(covered.sum()),opaque_mae=float(residual[covered].mean()) if covered.any() else None,bins=groups.tolist(),top=tops)
            out[key]=row
            print(label,key,np.round([row['cuda'],row['estimated'],row['mae'],*groups],4),[(v['id'],round(v['z_m'],2),round(v['mean'],4)) for v in tops[:3]],flush=True)
    return dict(sha=h,rows=out)
if __name__=='__main__':
    save(B/'records/foreground.json',dict(D=layer('D15',CONTROL),H=layer('H15',G/'15k/job/formal_SH/complete_015000.pt'),
       source=sha(__file__),bins=[.2,3,10,20,45],description='Approximate projection only. Static Gaussians 0.2 to 45m in front of a11, excluding vehicle, no tile truncation. CUDA is the official composited static contribution.'))

