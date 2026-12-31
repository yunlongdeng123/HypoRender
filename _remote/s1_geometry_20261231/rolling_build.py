"""Derive rolling-shutter constants solely from the raw acquisition and frozen grid."""
import hashlib,json,os,sys,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
OUT=W/HERE.name/'rolling'
S=W/'s1_scan_20261230/runtime'
P=OUT/'rolling.json'
def sha(data):
    return hashlib.sha256(data).hexdigest()
def checked(path,expected):
    buf=path.read_bytes()
    if sha(buf)!=expected:raise ValueError(str(path))
    return buf
def prepare():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert min(shutil.disk_usage(p).free for p in ('/',OUT))>10**10
    sys.path.insert(0,str(HERE.parent/'s1_unified_20261223'))
    import clock_check as cc,capture,numpy as np
    views=json.loads(checked(S/'views.json','0e2a66bc58ad30392859f0da6a1a293a867e43231df8ef76fca149ff67ffeaf0'))
    shift=json.loads(checked(S/'inputs/s1_dz.json','22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627'))['dz_m']
    transform=S/'inputs/transform_matrix.txt'
    checked(transform,'0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6')
    M=np.loadtxt(transform)
    scale=np.linalg.norm(M[:3,0])
    vmap={(v['raw'],v['camera']):v for v in views}
    assert len(vmap)==len(views)==597
    rows=[]
    for i,f in cc.records(*cc.SOURCES['065']):
        for cid,name in enumerate(cc.FRONT,1):
            key='CAM_'+name
            row=vmap[i,key]
            c,=[j for j in f.context.camera_calibrations if j.name==cid]
            im,=[j for j in f.images if j.name==cid]
            cal=capture.calibration(c,im,960,640)
            assert c.width==1920 and c.height==1280 and cal['direction']==cc.pb.CameraCalibration.RIGHT_TO_LEFT==4
            assert f.timestamp_micros==row['frame_timestamp_us'] and im.pose_timestamp==row['timestamp_s']
            assert im.camera_readout_done_time==row['readout_done_s'] and im.camera_trigger_time==row['trigger_s'] and im.shutter==row['shutter_s']
            K=cal['native']
            np.testing.assert_allclose(np.diag([.25,.25,1])@K,row['K'],atol=1e-9,rtol=0.)
            A=cal['c2w'].copy()
            A[2,3]+=shift[i]
            np.testing.assert_allclose(A,row['T_source_world_from_camera'],atol=1e-9,rtol=0.)
            A=M@A
            A[:3,:3]/=scale
            rows.append(dict(raw=i,camera=key,c2w=A.tolist(),t=row['model_timestamp'],
                v=cal['vel'].tolist(),omega=cal['omega'].tolist(),dist=cal['dist'].tolist(),
                fx=K[0,0],cx=K[0,2],width=c.width,wait=cal['wait'],duration=cal['duration']))
    assert len(rows)==597
    data=(json.dumps(dict(schema=1,source=cc.SOURCES['065'][-1],direction='RIGHT_TO_LEFT',scale=scale,rows=rows),allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    if P.exists():assert P.read_bytes()==data
    else:
        with P.open('xb') as h:h.write(data)
    print('rolling',len(rows),sha(data),len(data))
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError('rolling patch: '+a)
    return s.replace(a,b)
def runtime():
    data=checked(P,'e3f71f4af43a968301c7b1addc30999a43c119f160cc78778263cb04dbd41be9')
    renderer=checked(S/'code/rendering.py','6847c5f8a99aa14f350afe083c9e15882aee3e34bdcc262dda393626d5be69a1').decode()
    renderer=replace(renderer,'from pair_render import states,raster','from pair_render import states,raster\nfrom rolling_sensor import Rolling')
    renderer=replace(renderer,'        self.scene=SceneFacade(scene);','        self.rolling=Rolling(bank)\n        self.scene=SceneFacade(scene);')
    renderer=replace(renderer,'        s,d=states(cam,self.static,','        source=cam\n        cam,sensor=self.rolling.proxy(source)\n        s,d=states(cam,self.static,')
    renderer=replace(renderer,'        return s,d\n    def _pass','        return self.rolling.project(self,source,cam,sensor,s,d)\n    def _pass')
    engine=replace((HERE/'rolling.py').read_text(),'@ROLLING@',sha(data))
    for rel,src in [('code/rendering.py',renderer),('base_code/rolling_sensor.py',engine)]:
        compile(src,rel,'exec')
        yield rel,src.encode()
    yield 'base_code/rolling.json',data
if __name__=='__main__':prepare()
