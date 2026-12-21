"""Time- and calibration-bound OmniRe physical cameras, with independent checks against the original six triplets."""
from geometry import *
from evaluate import catalog
from finish_routes import manifest
from PIL import Image
sys.path.insert(0,str(B))
from prepare_inputs import processed
O=D/'omni'
SIX=[4,39,119,134,170,194]
CK='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
ROUTES=['real','native','recam','recon_recam','omni']
def once(p,v):
    if p.exists():require(read(p)==v,'changed '+str(p))
    else:save(p,v)

def plan():
    root=O/'six'
    ref=read(root/'query_packets.json')
    results=read(root/'render_complete.json')
    config=read(root/'configuration_alignment.json')
    require((config['fitted_images'],config['heldout_images'],config['fitted_times'])==(597,0,199),'omni split')
    split=read(W/'S1_front3_vehicle_box_only_20261210/checks/front3_contract.json','1fc45a3740df8af7f91ce537af4865ba6033dde231caf64533c32b2054d61ce6')
    require(split['temporal_split']=='raw%5!=4 fit, raw%5==4 held out' and split['fit_views']==480,'s1 split')
    require(read(root/'validation.json')['sha256']==CK and not results['camera_refinement'] and results['time_mode']=='native' and not results['diffusion'] and not results['geometry_edits'],'archive')
    poses={(p['raw'],s['camera']):s for p in ref['packets'] if p['case']=='yaw+0' for s in p['cameras']}
    original={(v['raw'],v['camera']) for v in results['views'] if v['case']=='yaw+0' and v['time_mode']=='native'}
    require(set(poses)==original=={(i,c) for i in SIX for c in CAM.values()},'archive shape')
    base=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
    t=np.linalg.inv(np.loadtxt(base/'ego_pose/000.txt'))
    require(np.allclose(t,ref['source_world_to_omnire'],atol=1.e-11,rtol=0),'scene')
    cams=list(CAM.values())
    axis=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]])
    data=[]
    errors=[]
    for i in range(199):
        for j,c in enumerate(cams):
            v=V[i,c]
            uv=np.loadtxt(base/f'intrinsics/{j}.txt').ravel()[:4]/4
            K=np.array([[uv[0],0,uv[2]],[0,uv[1],uv[3]],[0,0,1]])
            pose=np.array(v['T_source_world_from_camera'])
            rawpose=np.array(v['T_world_from_ego_exposure'])@np.loadtxt(base/f'extrinsics/{j}.txt')@axis
            require(np.allclose(K,v['K'],rtol=0,atol=1.e-10) and np.max(abs(pose-rawpose))<1.e-8,'physical')
            r=dict(camera=c,raw=i,K=v['K'],width=480,height=320,T_source_world_from_camera=pose.tolist(),T_omnire_from_camera=(t@pose).tolist(),
                   image_index=i*3+j,native_frame_normed_time=i/198,timestamp_s=v['timestamp_s'],model_timestamp=v['model_timestamp'],s1_train=i%5!=4)
            if i in SIX:
                orig=poses[i,c]
                require(all(r[k]==orig[k] for k in ('camera','K','width','height','image_index','model_timestamp','native_frame_normed_time')),'six inputs')
                errors.extend(float(np.max(abs(np.array(orig[k])-r[k]))) for k in ['T_source_world_from_camera','T_omnire_from_camera'])
                r['prior_png']=sha(check(root/f'{i}_{c}.png'))
            data.append(r)
    require(max(errors)<1.e-9,'alignment')
    record=dict(checkpoint=CK,source_40k=config['native_commit'],source_views=sha(check(VIEWS)),processed=sha(check(B/'prepare_inputs.py')),
                s1_split=[480,117],omni_split=[597,0],source_to_omni=t.tolist(),max_error=max(errors),rows=data)
    once(O/'plan.json',record)
    print('CALIBRATION',len(data),len(poses),max(errors))

def prepare(tag):
    require(tag in ('six','all'),'tag')
    items=read(O/'plan.json')['rows']
    originals=tag=='six'
    packets=[p for p in items if not originals or p['raw'] in SIX]
    if not originals:
        a=read(O/'renders/complete.json')
        require(a['checkpoint']==CK and len(a['rows'])==597 and a['plan']==sha(check(O/'plan.json')),'full render')
        files={(x['raw'],x['camera']):x for x in a['rows']}
    rdir=O/tag
    book,extra=catalog([manifest('recon_recam')])
    table=extra['recon_recam']
    rows=[]
    for p in packets:
        i,c=p['raw'],p['camera']
        v,m,_=book[i,c]
        require(v['timestamp_s']==p['timestamp_s'] and v['K_native']==p['K'] and v['T_source_world_from_camera']==p['T_source_world_from_camera'],'camera')
        b=check(O/f'six/{i}_{c}.png',p['prior_png']) if originals else check(files[i,c]['path'],files[i,c]['sha256'])
        im=Image.open(io.BytesIO(b));require(im.size==(480,320) and im.mode=='RGB','archive image')
        dest=rdir/'canvas'/f'{i:03}_{c}.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        canvas=processed(im)
        if not dest.exists():canvas.save(dest,compress_level=2)
        require(Image.open(dest).tobytes()==canvas.tobytes(),'canvas')
        def desc(n,prefix=''):
            return dict(path=n[prefix+'path'],sha256=n[prefix+'sha256'])
        images=dict(real=desc(v['source']),native=desc(v['condition']),recam=desc(m,'frame_'),
                  recon_recam=desc(table[i,c],'frame_'),omni=dict(path=str(dest),sha256=sha(check(dest))))
        for key,entry in images.items():check(entry['path'],entry['sha256'])
        rows.append(dict(raw=i,camera=c,images=images,source_sha256=sha(b)))
    once(rdir/'inputs.json',dict(routes=ROUTES,rows=rows,plan=sha(check(O/'plan.json')),tag=tag))
    print('READY',tag,len(rows))
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:prepare(sys.argv[1])
