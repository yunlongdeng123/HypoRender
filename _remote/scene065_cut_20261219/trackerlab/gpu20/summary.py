"""Recheck all six closed loops, including sensor bytes, model inputs and contacts, on CPU."""
from pathlib import Path
import json
import sys
import math
import numpy as np

D=Path(__file__).resolve().parent
T=D.parent
J=T.parent
sys.path[:0]=[str(T/'live'),str(T),str(J)]
import world,run,export_live,straight

CASES=['sd_live_native_L1','sd_live_native_base','sd2_clean_pair_L1','sd2_recam_pair_L1',
       'sd_straight_1_L1','sd_straight_1_base']

def light(a):
    if isinstance(a,float): return round(a,4)
    if isinstance(a,list): return [light(x) for x in a]
    if isinstance(a,dict): return {k:light(x) for k,x in a.items()}
    return a

def replay(stem,sc):
    folder=T/'live/review'
    s=world.read(folder/(stem+'.json'))
    assert stem==s['name']+'_'+s['label'] and s['fps']==10
    clip=folder/(stem+'.mp4')
    assert s['video_check']['sha256']==world.h(clip.read_bytes())
    assert s['video_check']['decoded_frames']==len(s['frames'])
    base=J/'work'/s['name']/s['label']
    old=run.Tracker
    try:
        if 'straight' in stem: run.Tracker=straight.Straight
        data,rows,args=export_live.audit(base)
        for f,r in zip(data['frames'],rows):
            f['views'],_,receipt=export_live.sensors(base,r,args,f['recam'])
            f.update(sensor_sha256=r['sensor']['receipt'],timestamp_us=receipt['timestamp_us'],
                     a17_pixels=r['sensor']['px']['a17'])
        assert export_live.verify_video(clip,base,data)==s['video_check']
    finally:
        run.Tracker=old
    assert world.obj_hash(data)==world.obj_hash({k:s[k] for k in data}),stem
    result={k:s[k] for k in ['name','label','clean','diffuse','collision','termination','verification','video_check']}
    result.update(metrics=s['metrics']['all'],video=clip.name,final_ego_to_lane_m=s['frames'][-1]['ego_to_lane_m'])
    frames=[]
    for i,(f,r) in enumerate(zip(s['frames'],rows)):
        assert f['raw']==i and f['recam']==(i in result['verification']['recam_raw'])
        yaw=r['actors']['ego'][2]
        axes=np.array([[math.sin(yaw),math.cos(yaw)],[-math.cos(yaw),math.sin(yaw)]])
        x,y,a=sc.log[i]['a9']
        length,width=sc.dims[i]['a9'][:2]
        v=world.unit(a)*length*.5
        left=world.unit(a+np.pi/2)*width*.5
        pts=np.array([x,y])+[v+left,v-left,-v-left,-v+left]
        f['boxes']['a9']=((pts-np.array(f['T_map_ego'])[:2,3])@axes).round(4).tolist()
        assert np.isclose(np.linalg.norm(np.diff(f['boxes']['a9'][:2],axis=0)),width,atol=.001)
        frames.append(light({k:f[k] for k in ('raw','time_s','speed','gap_m','ego_to_lane_m','boxes',
                                            'applied','score','plan','recam','hits','a17_pixels')}))
    print(stem,len(frames),result['metrics']['hits'],result['termination'],flush=True)
    return result,frames

def main():
    assert __debug__
    sc=world.Scene()
    results=[]; frames=[]
    for stem in CASES:
        result,seq=replay(stem,sc)
        results.append(result)
        frames.append(seq)
    fork=world.read(J/'work/sd2_recam_pair/fork.json')
    assert fork['rollouts']==[r['verification']['rollout_sha256'] for r in results[2:4]]
    assert fork['common_state_through']==20 and fork['shared_decisions']==[0,5,10,15]
    assert frames[2][:20]==frames[3][:20]
    assert frames[2][20]['boxes']==frames[3][20]['boxes']
    assert results[3]['verification']['recam_raw']==list(range(20,55,5))
    assert all(len(r['verification']['recam_raw'])==0 for i,r in enumerate(results) if i!=3)
    pinned=['scores_gpu.json','gpu20/fork.json','twogpu/stp3_gpu.json','twogpu/vad_gpu.json','reargpu/comparison.json','live/steering_check.json']
    out=dict(cases=results,shared=fork,states=sum(map(len,frames)),decisions=sum(r['metrics']['n'] for r in results),
             fixed_input_sources={k:world.h((T/k).read_bytes()) for k in pinned},
             single_step=world.read(D/'fork.json')['stats'])
    world.write(D/'gpu_results.json',out)
    js='const GPU='+json.dumps(dict(**out,frames=frames),separators=(',',':'),allow_nan=False)+';\n'
    assert len(js)<600000
    (D/'gpu_view.js').write_text(js,encoding='utf-8')
    print(out['states'],out['decisions'],len(js))

if __name__=='__main__':main()
