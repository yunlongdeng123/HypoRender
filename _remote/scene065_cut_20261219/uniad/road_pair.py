"""Offline logged-input A/B replay only. No scene rendering or label-conditioned input."""
from pathlib import Path
import hashlib,sys,json,gzip,os,subprocess,time,tempfile
import numpy as np
import cv2
U=Path(__file__).resolve().parent
J=U.parent.parent
sys.path.insert(0,str(U.parent))
import world
cv2.setNumThreads(1)
names=('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def prepare(sc,folder):
    src=J/'S1_full_scene_retrain_20261206/prepared/views.json'
    gold=J/'S1_front3_vehicle_box_only_20261210/extension40/media/step_035000'
    m=gold/'manifest.json'
    assert sha(src)=='193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'
    assert sha(m)=='3fae7267bd9ad9ece9f036894fdcdd87c90978a8fd6d1f45694a37888f44aeed'
    manifest=read(m)
    assert tuple(manifest['cameras'])==names and manifest['step']==35000
    source={(r['raw'],r['camera']):r for r in read(src)}
    track=J/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
    assert sha(track)==world.TRACK
    frames=json.loads(gzip.decompress(track.read_bytes()))['frames']
    queue={k:[] for k in ['actual','native']}
    proof=dict(calibration=sha(src),manifest=sha(m),weights=manifest['sha256'],shape=[480,320],frames=[],warmup_reference_checks=0)
    for i in range(0,96,5):
        p=gold/f'raw{i:03d}.png'
        assert sha(p)==manifest['frames'][i]['sha256']
        strip=cv2.imread(str(p))
        assert strip.shape==(320,1440,3)
        T=sc.poses[i]
        speed,rate=sc.motion(i)
        views={k:{} for k in queue}
        metadata=dict(raw=i,exposures={})
        for j,c in enumerate(names):
            short=c[4:].lower()
            ref=source[i,c]
            assert ref['frame_timestamp_us']==frames[i]['timestamp_us']
            f=Path(ref['image'])
            assert sha(f)==ref['sha256'] and cv2.imread(str(f)).shape==(320,480,3)
            n=folder/f'{short}_{i:03d}.png'
            rgb=strip[:,480*j:480*(j+1)]
            assert cv2.imwrite(str(n),rgb) and np.array_equal(cv2.imread(str(n)),rgb)
            K=np.array(ref['K']);K[:2,2]-=.5
            M=np.array(ref['T_source_world_from_camera'])
            M[:3,3]+=frames[i]['map_offset']
            if i<=10:
                base=U.parent/f'work/native115/base/raw{i:03d}/sensor.json'
                sample=read(base)['views'][short]
                assert np.max(np.abs(M-sample['T_map_camera']))<1e-9 and np.max(np.abs(K-sample['K']))<1e-9
                assert np.array_equal(rgb,cv2.imread(sample['path']))
                proof['warmup_reference_checks']+=1
            for k,path in [('actual',f),('native',n)]:
                views[k][short]=dict(path=str(path),K=K.tolist(),T_map_camera=M.tolist())
            metadata['exposures'][short]=dict(ts=ref['timestamp_s'],actual=ref['sha256'],native=sha(n))
        for k in queue:
            queue[k].append(dict(op='step',raw=i,views=views[k],T_map_ego=T.tolist(),speed=speed,yaw_rate=rate,timestamp=sc.t[i]))
        proof['frames'].append(metadata)
    return queue,proof

def main():
    sc=world.Scene()
    with tempfile.TemporaryDirectory(prefix='log_pair_',dir=U/'tmp') as folder:
        packets,proof=prepare(sc,Path(folder))
        print('CPU_INPUTS_OK',proof['warmup_reference_checks'],flush=True)
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
            if free>6144:break
            time.sleep(5)
        import serve,torch
        torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
        import pose101
        pose101.activate()
        model=serve.Agent()
        record=dict(inputs=proof,script_sha=sha(Path(__file__)),start_free_mib=free)
        for branch,queue in packets.items():
            record['init']=model.reset('scene065-log-replay')
            record[branch]=[]
            for q in queue:
                out=model.run(q)
                i=out['raw']
                if branch=='native' and i<=10:
                    prior=read(U.parent/f'work/native115/base/states/{i:03d}.json')
                    assert out['bgr_sha256']==prior['uniad']['bgr_sha256']
                    assert np.max(abs(np.array(out['plan'])-prior['plan']))<=1e-5
                record[branch].append(out)
                print(branch,i,len(out['tracks']),np.round(np.array(out['plan'])[:,1],3),flush=True)
        (U/'road_pair_raw.json').write_text(json.dumps(record,allow_nan=False))
if __name__=='__main__':main()
