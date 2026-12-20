"""Post-hoc audit and CPU-only export. Never read world labels in the policy process."""
import argparse,hashlib,json,math,os,sys,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent
J=D.parent.parent
sys.path[:0]=[str(D.parent),str(J)]
import benchmark as bm
import run,world
from world import read,h,unit
CAMS=run.CAMS
BGR=('front','front_right','front_left')
cv2.setNumThreads(1)
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(buf):return hashlib.sha256(np.ascontiguousarray(buf)).hexdigest()
def boxes(row,sc,T):
    # Four true horizontal rectangle corners, projected to current rear-axle XY axes.
    yaw=row['actors']['ego'][2]
    axes=np.array([[math.sin(yaw),math.cos(yaw)],[-math.cos(yaw),math.sin(yaw)]])
    vertices={}
    for name in ('ego','a17','a3'):
        x,y,a=row['actors'][name];length,width=sc.dims[row['raw']][name][:2]
        f=unit(a)*length*.5;left=unit(a+np.pi/2)*width*.5
        pts=np.array([x,y])+[f+left,f-left,-f-left,-f+left]
        local=(pts-T[:2,3])@axes
        if name=='ego':require(np.linalg.norm(local.mean(0)-[0,world.ARM])<.02,'rear axle position')
        require(abs(np.linalg.norm(local[1]-local[0])-width)<1e-6,'width')
        vertices[name]=local.round(6).tolist()
    return vertices

def image(p):
    im=cv2.imread(str(p))
    require(im is not None and im.shape==(320,480,3),str(p))
    return im

def sensors(folder,row,args,recam):
    i=row['raw']; path=folder/f'raw{i:03}'
    p=read(path/'sensor.json')
    require(row['sensor']['receipt']==bm.sha(path/'sensor.json'),'sensor receipt')
    require(p['actors']==row['actors'] and p['raw']==i and p['checkpoint']==run.MODEL,'wrong world')
    require(p['camera_error']<3.e-5 and p['rig_error']<1.e-8,'calibration')
    require(('road_atlas' in p)==args['clean'],'upstream road cleanup')
    frames={};metadata={}
    if recam:
        proof=read(path/'diffusion.json')
        require(proof['raw']==i and proof['inputs']==list(range(i-16,i+1)),'causal inputs')
        require(proof['grid']==args['grid'] and proof['steps']==12 and proof['diffusion'],'ReCam settings')
        require(proof['input_sha256']==[bm.sha(folder/f'raw{t:03}'/'front.png') for t in proof['inputs']],'condition bytes')
    for idx,cam in enumerate(CAMS):
        v=p['views'][cam];base=path/(cam+'.png')
        require(v['sha256']==bm.sha(base) and Path(v['path'])==base,'source file')
        im=image(base)
        require(digest(im[:,:,::-1])==v['rgb_sha256']==row['sensor']['rgb'][idx],'RGB hash')
        post=recam and cam=='front'
        used=path/'recam.png' if post else base
        if post:
            im=image(used)
            require(bm.sha(used)==proof['sha256']==row['sparsedrive']['diffused_front'],'ReCam bytes')
        frames[cam]=im
        m={k:v[k] for k in ('K','T_map_camera','exposure_s','exposure_offset_ms')}
        require(np.array(m['K']).shape==(3,3) and np.array(m['T_map_camera']).shape==(4,4),'matrix size')
        m.update(path=str(used.relative_to(folder)),source_sha256=v['sha256'],sha256=bm.sha(used),
                 rgb_sha256=digest(im[:,:,::-1]))
        metadata[cam]=m
    if 'sparsedrive' in row:
        policy=row['sparsedrive'];bgr=hashlib.sha256()
        for cam in BGR:
            require(policy['camera_sha256'][cam]==metadata[cam]['sha256'],'policy image')
            bgr.update(cv2.resize(frames[cam],(1600,900),interpolation=cv2.INTER_LINEAR))
        require(bgr.hexdigest()==policy['bgr_sha256'],'BGR input')
    return metadata,np.hstack([frames[c] for c in CAMS]),p

def audit(folder):
    sc=world.Scene();tr=read(folder/'rollout.json');rows=tr['states'];end=len(rows)-1
    args=read(folder.parent/'settings.json')['args'];driver=read(folder/'driver.json')
    require(tr['source']==world.TRACK and tr['checkpoint']==run.MODEL and tr['mode']=='model','method')
    require(driver['device']=='cuda' and driver['operators']=='native' and driver['plan_axes']=='right_forward_m','policy')
    require(driver['weight']=='a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad','checkpoint')
    require(tr['label']==folder.name and folder.name in ['L1','base'],'case')
    require(0<end<=args['end'] and (end==args['end'] or rows[-1]['hits']),'termination')
    require(tr['collision']==([end,rows[-1]['hits']] if rows[-1]['hits'] else None),'contact record')
    require([r['raw'] for r in rows if 'sparsedrive' in r]==list(range(0,end,5)),'decision cadence')
    expected_recam=list(range(args['start'],end,5)) if args['diffuse'] else []
    require(tr.get('recam_raw',[])==expected_recam,'ReCam coverage')
    prev=None;tracker=run.Tracker();out=[];scores=[];err=0.;pose=0.
    for i,r in enumerate(rows):
        require(i==r['raw'] and abs(r['time_s']-sc.t[i])<1e-8 and read(folder/'states'/f'{i:03}.json')==r,'state history')
        if i<=10:ego=sc.log[i]['ego'];v,w=sc.motion(i)
        actors=dict(sc.log[i],ego=ego)
        if folder.name=='L1':actors['a17']=sc.cut[i].tolist()
        require(world.obj_hash(actors)==r['state'] and run.snapshot(actors)==r['actors'],'state hash')
        require(abs(v-r['speed'])<1.e-8 and abs(w-r['rate'])<1.e-8,'dynamics')
        require(world.contacts(prev,actors,sc.dims[i])==r['hits'] and (i==end or not r['hits']),'contact')
        for k,x in sc.metrics(i,actors).items():require(abs(r[k]-x)<1.e-8,'world metrics')
        T=sc.rear(i,ego)
        score=None
        if 'sparsedrive' in r:
            policy=r['sparsedrive']
            require(policy['raw']==i and policy['pose_check']['history']==(i>0),'policy history')
            pose=max(pose,policy['pose_check']['max_error'])
            plan=np.asarray(r['plan']);require(plan.shape==(6,2) and np.isfinite(plan).all(),'plan shape')
            err=max(err,float(abs(plan-np.asarray(policy['plan_streetworld'])+[0.,.9437130093574524]).max()))
            tracker.set_plan(plan,ego,v)
            step=dict(policy,plan=r['plan'])
            require(len(policy['tracks'])==300,'candidate count')
            for x in policy['tracks']:
                require(np.isfinite(x['box']).all() and 0<=x['score']<=1,'invalid model output')
            score=bm.classify(step,bm.actors(sc,r));scores.append(score)
        if 10<=i<end:
            dt=sc.t[i+1]-sc.t[i]
            cmd=tracker.command(ego,v,sc.t[i]-sc.t[i-i%5],dt)
            require(cmd==r['applied']==r['control'],'controller replay')
            ego,v,w=world.advance(ego,v,cmd['accel'],cmd['steer'],dt)
        else:require('applied' not in r,'unexpected action')
        prev=actors
        f={k:r.get(k) for k in ('raw','time_s','speed','gap_m','lateral_m','applied','plan','hits','a17_to_lane_m','ego_to_lane_m')}
        f.update(boxes=boxes(r,sc,T),score=score,recam=i in expected_recam,
                 T_map_ego=T.tolist(),bgr_sha256=r.get('sparsedrive',{}).get('bgr_sha256'),
                 image_tensor_sha256=r.get('sparsedrive',{}).get('image_tensor_sha256'))
        out.append(f)
    require(err<1e-6 and pose<1e-4,'displacement or pose error')
    final=rows[-1]
    report=dict(name=folder.parent.name,label=folder.name,policy='SparseDrive-S',fps=10,width=1440,height=320,
        camera_order=CAMS,frame_axes='rear axle right,forward meters',clean=args['clean'],diffuse=args['diffuse'],
        collision=tr['collision'],termination=dict(raw=end,reason='collision' if final['hits'] else 'horizon',
        hits=final['hits'],speed=final['speed'],gap_m=final['gap_m']),
        metrics=dict(all=bm.metrics(scores,True),late=bm.metrics([s for s in scores if s['raw']>=60],True)),
        verification=dict(rollout_sha256=bm.sha(folder/'rollout.json'),driver_sha256=bm.sha(folder/'driver.json'),
            settings_sha256=bm.sha(folder.parent/'settings.json'),benchmark_sha256=bm.sha(D.parent/'benchmark.py'),
            export_sha256=bm.sha(Path(__file__)),policy_weight=driver['weight'],max_pose_error=pose,
            max_plan_error_m=err,frames=len(rows),decisions=len(scores),recam_raw=expected_recam),frames=out)
    return report,rows,args

def verify_video(path,folder,report):
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=width,height,nb_frames,r_frame_rate,codec_name','-of','json',str(path)]))['streams']
    require(len(probe)==1 and probe[0]['codec_name']=='h264' and probe[0]['width']==1440 and
            probe[0]['height']==320 and probe[0]['r_frame_rate']=='10/1' and
            int(probe[0]['nb_frames'])==len(report['frames']),'MP4 metadata')
    cap=cv2.VideoCapture(str(path)); maxerr=0.
    try:
        for frame in report['frames']:
            ok,im=cap.read(); require(ok and im.shape==(320,1440,3),'MP4 decode')
            for k,cam in enumerate(CAMS):
                src=image(folder/frame['views'][cam]['path'])
                maxerr=max(maxerr,float(cv2.absdiff(im[:,k*480:(k+1)*480],src).mean()))
        require(not cap.read()[0] and maxerr<10.,'MP4 synchronization')
    finally:cap.release()
    return dict(codec='h264',decoded_frames=len(report['frames']),max_camera_mae_255=round(maxerr,5),
                sha256=bm.sha(path),bytes=path.stat().st_size)

def export(name,label):
    require(Path(name).name==name and name not in ('','.','..') and label in ('L1','base'),'case path')
    folder=J/'work'/name/label
    report,rows,args=audit(folder)
    dest=D/'review';dest.mkdir(exist_ok=True)
    stem=name+'_'+label; report['video']=stem+'.mp4'
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        movie=Path(temp)/report['video']
        cmd=['ffmpeg','-v','error','-f','rawvideo','-video_size','1440x320','-pixel_format','bgr24',
             '-framerate','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast',
             '-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for f,row in zip(report['frames'],rows):
                f['views'],image_row,receipt=sensors(folder,row,args,f['recam'])
                f['sensor_sha256']=row['sensor']['receipt']
                f['timestamp_us']=receipt['timestamp_us']
                f['a17_pixels']=row['sensor']['px']['a17']
                proc.stdin.write(image_row.tobytes())
            proc.stdin.close()
            require(proc.wait()==0,'MP4 encode')
        report['video_check']=verify_video(movie,folder,report)
        out=Path(temp)/(stem+'.json')
        out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        os.replace(movie,dest/movie.name)
        os.replace(out,dest/out.name)
    print(stem,report['termination'],report['metrics']['all'],report['video_check'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',nargs='+',help='each entry is a run name followed by /L1 or /base')
    for case in ap.parse_args().cases:
        export(*case.split('/'))

