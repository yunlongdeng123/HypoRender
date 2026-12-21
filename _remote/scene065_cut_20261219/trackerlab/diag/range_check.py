"""CPU-only verification of the native renderer contract using archived sensor outputs."""
import json
import os
import subprocess
import sys
from pathlib import Path
import cv2
from range_probe import D, J, T, TIMES, CV_ORDER, MODEL, plan, physics, read, require, sha, triplet, write
from run import ROOT, Service


def verify():
    cv2.setNumThreads(1)
    require(ROOT == J and Service.__module__ == 'run', 'renderer path')
    sensor = J/'sensor'
    py = Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
    subprocess.run(['bash','-n','launch.sh'], cwd=sensor, check=True)
    require(py.is_file() and str(py) in (sensor/'launch.sh').read_text(), 'renderer interpreter')
    pre = read(D/'range_probe.json')
    require(pre == json.loads(json.dumps(plan())), 'preflight mismatch')
    idx = read(T/'inputs.json')
    # Exercise the service's actual pose transforms without calling init() or querying CUDA.
    test = """
from pathlib import Path
import numpy as np
import json,sys
import service as s
binding = s.na.check()
assert binding['binding_verified'] and not binding['gpu_queries']
tags = s.gpu._read(s.na.DATA/'actor_mapping.json')['track_to_owner']
assert tags['YvA59bBZRRmPjWGrqz0zGg']==18
assert s.JOB==Path(sys.argv[1])
for req in json.load(sys.stdin):
    p = Path(req['out'])
    assert s.JOB in p.parents and p.is_absolute() and p.resolve()==p
    for k,target in req['actors'].items():
        delta=s.matrix(req['ref'][k],target)
        A=s.anchor(delta,np.asarray(req['offset']))
        point = np.array([*req['ref'][k][:2],0.0,1.0])
        point[:3] += s.gpu.OFFSET-req['offset']
        actual=(A@point)[:3]-s.gpu.OFFSET+req['offset']
        assert np.linalg.norm(actual[:2]-target[:2])<1e-8
print(json.dumps(dict(exposures=binding['exposures'],checkpoint=s.gpu.SHA,owner=18,gpu_queries=binding['gpu_queries'])))
"""
    from world import Scene
    sc = Scene()
    frames = physics()
    reqs = []
    checks = []
    for r in pre['rows']:
        i = r['raw']
        rec = idx['frames'][i//5]
        reqs.append(dict(raw=i,actors=r['actors'],timestamp_us=rec['timestamp_us'],
                         ref={k:sc.log[i][k] for k in r['actors']},offset=frames[i]['map_offset'],
                         out=str(D/'range_renders'/('raw%03d'%i)/r['name'])))
        if r['offset_m']:
            continue
        native = rec['variants']['native']
        dst = (J/native['views']['front']['path']).parent
        p = read(dst/'sensor.json')
        require(p['raw']==i and p['ok'] and p['actors']==r['actors'] and p['renderer']=='native_35k_gpu'
                and p['timestamp_us']==rec['timestamp_us'] and p['checkpoint']==MODEL and not p['diffusion'],
                'native frame receipt')
        for k,rig in rec['rig'].items():
            v = p['views'][k]
            require(all(v[key]==rig[key] for key in ('exposure_s','K','T_map_camera')) and
                    v['path']==str(dst/(k+'.png')) and v['owner_px']['a17']==r['reference']['owner_px'][k],
                    'camera binding')
        require(p['views']['front']['owner_boxes']['a17']==r['reference']['front_owner_xyxy'], 'owner')
        pixels = triplet({k:(dst/(k+'.png'),p['views'][k]['sha256']) for k in CV_ORDER})
        require(pixels==native,'archived three-camera input')
        checks.append(dict(raw=i,bgr=pixels['bgr'],sensor_sha256=sha(dst/'sensor.json')))
    require(tuple(r['raw'] for r in checks)==TIMES,'coverage')
    p = subprocess.run([str(py),'-B','-c',test,str(J)], cwd=sensor, check=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                                MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                       input=json.dumps(reqs,allow_nan=False),stdout=subprocess.PIPE)
    binding = json.loads(p.stdout.strip().splitlines()[-1])
    require(binding['checkpoint']==MODEL and binding['exposures']==597,'weights/exposure')
    files = [Path(__file__),D/'range_probe.py',D/'range_probe.json',J/'run.py',T/'inputs.py',
             sensor/'service.py',sensor/'launch.sh']
    proof = dict(code={str(f.relative_to(J)):sha(f) for f in files},binding=binding,
                 request_transforms=len(reqs),archived_zero=checks,new_native_renders=0)
    write(D/'range_check.json',proof)
    print(len(reqs),'requests',len(checks),'archived zero offsets verified',binding)


if __name__=='__main__':
    verify()
