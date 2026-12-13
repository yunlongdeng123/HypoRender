"""Evaluate appearance on matched real CPU queries, retaining only selected display assets."""
import sys,subprocess
from renderer import *
from capture import fingerprint

def edit_sha():
    return hashlib.sha256(''.join(sha(ROOT/n) for n in ('renderer.py','appearance.py','road_patch.py','ground.py','scene.py','registry.json')).encode()).hexdigest()

def read_frame(p):
    with np.load(p,allow_pickle=False) as d:return dict(d)
def ctx(k):
    p=ROOT/'cpu'/CAMS[k]
    record=read(p/'done.json')
    base=read_frame(p/'base.npz')
    ref,edit=donors(k,read_frame(p/'delete_a9.npz') if k==1 else None)
    return base,np.array(record['K']),np.array(record['T']),ref,edit

def produce(k,state,q,road,ctxs):
    base,K,T,ref,edit=ctxs[k]
    result=enrich(base,state,K,T,q,ref,edit,road)
    mask=(state['rgb'].astype('f')*.3).astype('uint8')
    for part,color in [('unresolved',(231,80,83)),('prior',(52,218,209)),('qwen',(255,174,64)),('road',(177,111,255))]:
        mask[result[part+'_mask']]=color
    if k!=1:assert not result['qwen_mask'].any()
    assert not (result['qwen_mask'] & (state['owner']==NAMES['a9'])).any()
    return dict(native=state['rgb'],control=result['control'],candidate=result['rgb'],mask=mask),result

def pack(dest,files,paths):
    for p in paths:
        files[p.relative_to(dest).as_posix()]=dict(sha=sha(p),bytes=p.stat().st_size)

def snapshots(dest):
    data=read(ROOT/'plan.json')
    geo=read(ROOT/'geometry.json')
    assert geo['integrity_passed'] and geo['plan_sha256']==sha(ROOT/'plan.json')
    world=World(data['source'])
    road=load_road(ROOT/'road.npz')
    ctxs=[ctx(k) for k in range(3)]
    items=[];files={}
    for case in data['records']:
        if not case['probe']:continue
        key=case['key'];q=world.compile(**case['request'])
        item=dict(key=key,group=case['group'],t=q['timestamp'],contacts=case['contacts'],gap_m=case['gap_m'],views={})
        for name in ('ego',*P0):
            if name in q['roster']:
                diff=np.linalg.inv(world.P[name])@q['roster'][name]['pose']
                item[name]=[round(float(v),5) for v in (diff[0,3],diff[1,3],math.degrees(math.atan2(diff[1,0],diff[0,0])))]
        info=[]
        for k,camera in enumerate(CAMS):
            folder=ROOT/'cpu'/camera
            state=read_frame(folder/(key+'.npz'))
            row=read(folder/(key+'.json'))
            assert row['sha']==sha(folder/(key+'.npz'))
            pictures,res=produce(k,state,q,road,ctxs)
            if key=='base':assert np.array_equal(pictures['candidate'],state['rgb'])
            if key in ('a9_3','E4_048','delete_a3','E5_042'):
                again,other=produce(k,state,q,road,ctxs)
                assert all(np.array_equal(im,again[n]) for n,im in pictures.items()) and other['stats']==res['stats']
            view=dict(owner_pixels=row['owner_pixels'],stats=res['stats'],shadow_delta=row['max_shadow_delta'],changed=row['changed'])
            item['views'][camera]=view
            for stage,im in pictures.items():
                file=dest/'media'/key/(camera+'_'+stage+'.png')
                file.parent.mkdir(parents=True,exist_ok=True)
                assert cv2.imwrite(str(file),im[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
                pack(dest,files,[file])
            if k:
                st=res['stats']
                info.append([st[x+'_pixels'] for x in ['exposed','prior','qwen','road','unresolved']]+[st['dark_before'],st['dark_after']])
        print(key,info,flush=True)
        items.append(item)
    payload=dict(checkpoint=SHA,anchor_raw=70,method_sha=edit_sha(),plan_sha=sha(ROOT/'plan.json'),
                 road_sha=sha(ROOT/'road.npz'),trajectory_sha=data['trajectory_sha'],rows=items,files=files)
    assert len(items)==31 and len(files)==372
    save(dest/'snapshots.json',payload)

FF=Path('/root/autodl-tmp/envs/dggt_data_cpu/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2')
def motion(dest):
    snapshots=read(dest/'snapshots.json')
    assert snapshots['method_sha']==edit_sha()
    data=read(ROOT/'plan.json')
    rows={r['key']:r for r in data['records']}
    world=World(data['source'])
    road=load_road(ROOT/'road.npz')
    ctxs=[ctx(k) for k in range(3)]
    files={};clips={}
    for case,cams,last,label in [('E4',[1],80,'queue'),('E4',[0,1,2],48,'queue_rig'),('E5',[0,1,2],48,'ego_rig')]:
        out=dest/'media'/(label+'.mp4')
        w,h=(960,320) if len(cams)==1 else (1440,640)
        args=[str(FF),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',str(w)+'x'+str(h),'-r','10','-i','-',
              '-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','14','-g','10','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
        entries=[];prev=None
        with subprocess.Popen(args,stdin=subprocess.PIPE) as child:
            for t in range(30,last+1):
                key=case+'_%03d'%t
                q=world.compile(**rows[key]['request'])
                frames=[];summ={}
                for k in cams:
                    c=CAMS[k]
                    p=ROOT/'motion'/c/(key+'.npz')
                    assert read(p.with_suffix('.json'))['sha']==sha(p)
                    pics,res=produce(k,read_frame(p),q,road,ctxs)
                    if rows[key]['probe']:
                        for name in ('native','candidate'):
                            check=cv2.imread(str(dest/'media'/key/(c+'_'+name+'.png')))[:,:,::-1]
                            assert np.array_equal(check,pics[name])
                    summ[c]=res['stats']
                    frames.append(pics)
                panel=[np.hstack([p[m] for p in frames]) for m in ('native','candidate')]
                im=np.hstack(panel) if len(cams)==1 else np.vstack(panel)
                child.stdin.write(im.tobytes())
                # Fixed central vehicle crop, not object-aligned. Log all transitions for review.
                patch=np.stack([frames[cams.index(1)][m][140:285,155:320] for m in ('native','candidate')]).astype('f')
                entries.append(dict(t=t,sha=fingerprint(im),views=summ,delta=None if prev is None else abs(patch-prev).mean((1,2,3)).tolist()))
                prev=patch
        assert child.returncode==0
        v=cv2.VideoCapture(str(out))
        assert abs(v.get(cv2.CAP_PROP_FPS)-10)<1e-6
        count=0
        while True:
            ok,pic=v.read()
            if not ok:break
            assert pic.shape==(h,w,3)
            count+=1
        v.release()
        assert count==len(entries)
        clips[label]=dict(frames=count,fps=10,shape=[h,w],entries=entries)
        pack(dest,files,[out])
        print(label,count,files['media/'+out.name],flush=True)
    save(dest/'motion.json',dict(clips=clips,files=files,method_sha=edit_sha()))

if __name__=='__main__':
    cv2.setNumThreads(1)
    action,folder=sys.argv[1:]
    assert folder.isalnum()
    dest=ROOT/folder
    {'snapshots':snapshots,'motion':motion}[action](dest)
