"""Independent differentiable replay and a four-time deletion commutation check."""
from angular import *
from sky_response import SkyCamera,torch
torch.set_num_threads(1)
def t(x):return torch.from_numpy(np.ascontiguousarray(x))
def rays(i,c):
    row=v[i,c];R=np.asarray(row['T_source_world_from_camera'])[:3,:3]
    yy,xx=np.indices((320,480))
    a=np.stack((xx+.5,yy+.5,np.ones(yy.shape)),-1)@np.linalg.inv(row['K']).T
    a/=np.linalg.norm(a,axis=2,keepdims=True)
    return t(a@R.T)
def png(x):return np.rint(np.clip(x.detach().permute(1,2,0).numpy(),0,1)*255).astype('B')
def predict(op,rays,c,x,env,alpha,**extra):
    q=dict(render=t(x).permute(2,0,1).double(),env_rgb=t(env).permute(2,0,1),alpha=t(alpha)[None].double(),**extra)
    out=op(q,rays,c)
    assert all(out[k] is a for k,a in q.items()) and 'display_rgb' not in q
    try:op(out,rays,c)
    except ValueError:pass
    else:raise ValueError('double application')
    return png(out['display_rgb'])
def main():
    op=SkyCamera.from_fit(D/'supported.npz',K/'records/restrict.json');assert not list(op.parameters())
    old=W/'s1_a3_visibility_20261225/p01'
    hist=read(old/'complete.json')
    assert hist['checkpoint']==spec['checkpoint']
    selected=read(D/'manifest_restrict.json')
    imgs={(r['raw'],r['camera']):r['sha'] for r in selected['views'] if r['model']=='supported'}
    rows=[];edits=[];road_n=sky_n=road_a=sky_a=0
    for (i,c),h in imgs.items():
        f=H/'native/layers'/(frozen[i,c]['name']+'.npz')
        assert sha(f)==frozen[i,c]['layers']
        with np.load(f,allow_pickle=False) as q:
            env=q['env'];alpha=q['alpha'];x=q['rgb']+(1-alpha[...,None])*env
        dirs=rays(i,c)
        out=predict(op,dirs,c,x,env,alpha)
        target=D/'supported'/f'{i:03}_{c}.png'
        assert h==sha(target)
        diff=abs(out.astype(int)-cv2.imread(str(target))[:,:,::-1])
        assert diff.max()<=1 and diff.mean()<1e-4
        rows.append(dict(raw=i,camera=c,max=int(diff.max()),changed=int((diff>0).any(2).sum())))
        r=v[i,c];assert sha(r['semantic'])==r['input_sha256']['semantic']
        seg=np.load(r['semantic']);active=(env!=.5).any(-1)
        ok=cv2.imread(r['valid'],0)>0
        for k in (0,10):
            region=(seg==k)&ok;n=int(region.sum());a=int((active&region).sum())
            if k==0:road_n+=n;road_a+=a
            else:sky_n+=n;sky_a+=a
        if i not in (69,79,84,94):continue
        name=f'{i:03}_{cam.index(c)+1}';p=old/(name+'.npz')
        assert hist['views'][name]['sha']==sha(p) and hist['views'][name]['delete_a3_max']==0
        with np.load(p,allow_pickle=False) as q:
            assert np.array_equal(q['keep'],np.rint(x.clip(0,1)*255).astype('B')) and np.array_equal(q['alpha'],alpha)
            pair=[]
            for arm in ('keep','delete'):
                a=q['alpha' if arm=='keep' else 'delete_alpha']
                pair.append(predict(op,dirs,c,q[arm].astype(float)/255,env,a,depth=t(q['depth' if arm=='keep' else 'delete_z']),actor=t(q[arm+'_id'])))
            unchanged=(q['keep']==q['delete']).all(2)&(q['alpha']==q['delete_alpha'])
            assert np.array_equal(pair[0][unchanged],pair[1][unchanged])
            contribution=q['a3']>.5
            if c==cam[1]:assert unchanged.all() and not contribution.any()
            mask=lambda a: int(a.sum())
            edits.append(dict(raw=i,camera=c,unchanged=mask(unchanged),outside_changes=0,affected=mask(~unchanged),
                dominant=mask(contribution),dominant_on_active_env=mask(contribution&active),
                replay_l1=float(abs(pair[0].astype(float)-out).mean()),removed_max=hist['views'][name]['delete_a3_max']))
    assert len(rows)==117 and len(edits)==12
    a=torch.rand(3,2,3,dtype=torch.double,requires_grad=True)
    b=torch.rand(1,2,3,dtype=torch.double,requires_grad=True)
    y=lambda x,z:op(dict(render=x,alpha=z,env_rgb=x.detach()+1.),dirs[:2,:3],c)['display_rgb']
    assert torch.autograd.gradcheck(y,(a,b))
    stats=dict(views=len(rows),max_delta=max(r['max'] for r in rows),changed=sum(r['changed'] for r in rows),
        gradcheck=True,road=[road_a,road_n],sky=[sky_a,sky_n],source=sha(K/'sky_response.py'),test=sha(Path(__file__)),reference=sha(D/'manifest_restrict.json'),
        caveat='Edit check uses archived RGB8 keep/delete and continuous alpha. Only assesses invariance to identical inputs, not edit image quality.',
        edits=edits,probes=rows)
    save(K/'records/operator.json',stats)
    print({k:v for k,v in stats.items() if k not in ('edits','probes')},sum(e['unchanged'] for e in edits))
if __name__=='__main__':main()

