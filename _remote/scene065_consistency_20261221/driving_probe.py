"""Original-path paired policy probe. GPU scoring is isolated from image generation."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
import cv2
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
D=W/A.name
J=D/'generation'
H=D/'driving'
CUT=W/'scene065_cut_20261219'
U=CUT/'trackerlab/diag'
CACHE=CUT/('sensors_'+A.name)
sys.path.insert(0,str(U))
import real
from inputs import CV_ORDER
from world import write
from real import read,sha,require
cv2.setNumThreads(1)
BASE=W/'S1_front3_recam199_20261211/recam/prepared/keep/manifest.json'
CLIP=J/'qwen_full/clip/outputs.json'
assert __debug__
def make_variant(raw,entries):
    # A dedicated SSD-only sensor subtree is required by the VAD adapter.
    h=hashlib.sha256()
    views={}
    for name in CV_ORDER:
        path,pin,pix=entries[name]
        path=Path(path)
        require(sha(path)==pin and path.suffix=='.png','png')
        dest=CACHE/pin[:2]/(pin+'.png')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            with dest.open('xb') as out:out.write(path.read_bytes())
        require(sha(dest)==pin and CUT in dest.resolve().parents,'private sensor cache')
        x=cv2.imread(str(dest),cv2.IMREAD_UNCHANGED)
        require(x.shape==(480,832,3) and x.dtype==np.uint8 and
                hashlib.sha256(x[:,:,::-1].tobytes()).hexdigest()==pix,'RGB')
        raster=cv2.resize(x,(1600,900),interpolation=cv2.INTER_LINEAR)
        h.update(raster)
        views[name]=dict(path=str(dest.relative_to(CUT)),sha256=pin,bgr=hashlib.sha256(raster).hexdigest())
    return dict(views=views,bgr=h.hexdigest())

def prepare():
    require(sha(BASE)=='f987a7900add8782f1a5211252e3b0c107a951a2acd9fabfda2267be59594079','baseline')
    require(sha(CLIP)==read(D/'review/clip/findings.json')['outputs_sha256'],'review binding')
    b={(v['raw'],v['camera']):v for v in read(BASE)['rows']}
    q={(v['raw'],v['camera']):v for v in read(CLIP)['rows']}
    require(len(b)==597 and len(q)==39,'counts')
    smooth=read(H/'smooth/outputs.json')
    require(smooth['raw_qwen']==sha(CLIP) and smooth['script']==sha(A/'smooth.py'),'smoothing')
    s={(r['raw'],r['camera']):r for r in smooth['rows']}
    rr={}
    for key in CV_ORDER:
        cam='CAM_'+key.upper()
        rr[cam]=read(BASE.parents[2]/'merged/keep'/cam/'complete.json')['rows']
    geometry=real.paths()
    prior={r['raw']:r for p in (0,4) for r in real.frames(p)}
    frames=[]
    for raw in range(62):
        row,_=real.geometry(raw,*geometry)
        if raw in prior:require(all(prior[raw][k]==v for k,v in row.items()),'preprocessing')
        sources={'native':{}}
        if 39<=raw<=51:sources.update(qwen={},smooth={},real={},recam={})
        for key in CV_ORDER:
            k=raw,'CAM_'+key.upper()
            v=b[k]
            cam=row['rig'][key]
            require(cam['exposure_s']==v['timestamp_s'] and v['source_target_pose_max_error']==0 and v['lateral_offset_m']==0,'pose')
            K=np.array(v['pixel_resampling_affine'])@cam['K']
            check=np.array(v['K_processed_conventional'])
            check[:2,2]-=.5
            require(np.allclose(check,K,atol=1.e-7,rtol=0),'pixel convention')
            cam['K']=K.tolist()
            z=v['condition']
            sources['native'][key]=(z['path'],z['sha256'],z['rgb_sha256'])
            if 'qwen' in sources:
                r=q[k]
                require(z['sha256']==r['source_condition_sha256'],'clip input')
                require(s[k]['qwen_sha256']==r['frame_sha256'] and s[k]['source_condition_sha256']==z['sha256'],'smoothing source')
                rec=rr[k[1]][raw]
                require(rec['camera']==k[1] and rec['raw']==raw==rec['donor_raw'],'ReCam raw')
                for arm,m in [('qwen',r),('smooth',s[k]),('recam',rec)]:
                    sources[arm][key]=(m['frame_path'],m['frame_sha256'],m['frame_rgb_sha256'])
                ph=v['source']
                sources['real'][key]=(ph['path'],ph['sha256'],ph['rgb_sha256'])
        row['variants']={arm:make_variant(raw,items) for arm,items in sources.items()}
        require(len(set(t['bgr'] for t in row['variants'].values()))==len(sources)-int(raw==39),'variant copy')
        frames.append(row)
    write(H/'paired_inputs.json',dict(frames=frames,clip=sha(CLIP),native=sha(BASE),raw_range=[0,61],
         camera_order=CV_ORDER,source_wh=[832,480],policy_wh=[1600,900],code={str(f):sha(f) for f in
          [U/'real.py',U/'runtime.py',U/'sweep.py',U.parent/'benchmark.py',CUT/'world.py',CUT/'run.py']}))
    print('PREPARED',sha(H/'paired_inputs.json'),len(frames),len(q),flush=True)

def parse_test():
    import real_parser as p
    for f,h in p.PIN.items():require(sha(f)==h,'parser drift')
    p.views.setup(cpu=True)
    ns=p.uniad_parser()
    rows=read(H/'paired_inputs.json')['frames']
    tests=[]
    for i in range(39,52):
        frame=rows[i]
        first=rows[i%5]
        for name in ('uniad','vad','sparsedrive'):
            hashes=[]
            for arm in ('native','qwen','smooth','real','recam'):
                if name=='uniad':
                    agent=p.SimpleNamespace(cams=ns['cameras'],norm=ns['img_norm_cfg'],hist=ns['history'],parse=ns['parse_raw'],
                          token='test',last=-np.inf,zero=np.array(first['T_map_ego']),rear=p.REAR)
                    v=frame['variants'][arm]
                    q=dict(frame,timestamp=(frame['timestamp_us']-first['timestamp_us'])*1e-6,
                           views={k:dict(c,path=str(CUT/v['views'][k]['path'])) for k,c in frame['rig'].items()})
                    proc,data,meta=ns['run'](agent,q)
                    require(hashlib.sha256(b''.join(m.tobytes() for m in proc[:3])).hexdigest()==v['bgr'],'BGR')
                    require(all(not a.any() for a in proc[3:]) and p.torch.isfinite(data['img']).all(),'inputs')
                    for j,k in enumerate(CV_ORDER):
                        cam=frame['rig'][k]
                        a,b=1600/832,900/480
                        K=np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1.]])@cam['K']
                        xyz=K@(np.linalg.inv(cam['T_map_camera'])@frame['T_map_ego']@p.L2E)[:3]
                        require(np.allclose(xyz,meta['lidar2img'][j][:3],rtol=0,atol=1e-6),'UniAD projection')
                    h=hashlib.sha256(data['img'].numpy()).hexdigest()
                    geom=np.r_[np.ravel(meta['lidar2img']),meta['can_bus']]
                else:
                    h,geom=p.parse(name,frame,arm,first,ns)
                if arm=='native':previous=geom
                else:require(np.array_equal(geom,previous),'metadata shift')
                hashes.append(h)
            require(len(set(hashes))==5-int(i==39),'image tensor copy')
            tests.append(dict(raw=i,name=name,image_hashes=hashes))
        print('PARSED',i,flush=True)
    write(H/'paired_parsers.json',dict(source=sha(H/'paired_inputs.json'),checks=tests,script=sha(Path(__file__)),gpu_calls=0))

def run(device,name,out):
    import torch
    from runtime import Policy
    from sweep import measure,agree
    data=read(H/'paired_inputs.json')
    proof=read(H/'paired_parsers.json')
    require(proof['source']==sha(H/'paired_inputs.json') and len(proof['checks'])==39,'input audit')
    require(all(sha(Path(p))==s for p,s in data['code'].items()),'runtime drift')
    require(not out.exists() and H in out.parents,'output')
    t=time.monotonic()
    policy=Policy(name,device)
    expected=read(U/'gpu/gpu1221a/log'/name/'complete.json')['weight']
    require(policy.weight==expected,'model mismatch')
    phases=[]
    calls=0
    def step(frame,which):
        nonlocal calls
        sensor=frame['variants'][which]
        bare={k:v for k,v in frame.items() if k!='variants'}
        pred=policy.run(bare,sensor,first)
        calls+=1
        # Truth only enters scoring, after inference. No action or matching feedback.
        xy=real.truth(frame['raw'])
        rec={k:pred[k] for k in ('bgr','plan','prev_bev','raw')}
        rec['n_tracks']=len(pred['tracks'])
        for actor in ('a17','a11','a9'):
            if actor in xy:rec[actor]=measure(pred,xy,actor,policy.pre)
        require(rec['bgr']==sensor['bgr'] and np.isfinite(rec['plan']).all(),'prediction')
        return rec
    for p in (4,0,1,2,3):
        seq=data['frames'][p::5]
        require(np.all(np.abs(np.diff([f['timestamp_us'] for f in seq])-500000)<10000),'clock')
        first={k:v for k,v in seq[0].items() if k!='variants'}
        policy.reset()
        head=[step(f,'native') for f in seq if f['raw']<39]
        snapshot=policy.snapshot()
        arms={}
        for arm in (['native','qwen','smooth','real','recam','only049','except049','repeat'] if p==4 else ['native','qwen','smooth','real','recam','repeat']):
            policy.restore(snapshot)
            group=list(head)
            for frame in seq:
                i=frame['raw']
                if i<39:continue
                use=(39<=i<=51 and (arm=='qwen' or (arm=='only049' and i==49) or (arm=='except049' and i!=49)))
                which=arm if 39<=i<=51 and arm in ('smooth','real','recam') else ('qwen' if use else 'native')
                group.append(step(frame,which))
            arms[arm]=group
            print(name,p,arm,calls,[(r['raw'],r['a17']['hit'],r['a17']['forward_05s']) for r in group[len(head):]],flush=True)
        checks=[agree(a,b) for a,b in zip(arms['native'][len(head):],arms['repeat'][len(head):])]
        for a,b in zip(arms['native'],arms['qwen']):
            require((a['bgr']!=b['bgr'])==(39<=a['raw']<=51),'history')
        if p!=4:
            arms['only049']=arms['native']
            arms['except049']=arms['qwen']
        part=dict(phase=p,arms=arms,controls=checks,head=len(head),shared_otherphases=(p!=4))
        phases.append(part)
        write(out.parent/(name+'_phase%d.json'%p),part)
        del snapshot
    require(calls==187,('forward count',calls))
    if device=='cuda':torch.cuda.synchronize()
    write(out,dict(model=name,device=device,weight=expected,phases=phases,calls=calls,
         script=sha(Path(__file__)),inputs=proof['source'],parsers=sha(H/'paired_parsers.json'),torch=str(torch.__version__),
         closed_loop=False,elapsed=time.monotonic()-t,
         peak_mib=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None))
    print('DONE',name,calls,sha(out),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='parse':parse_test()
    else:run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))

