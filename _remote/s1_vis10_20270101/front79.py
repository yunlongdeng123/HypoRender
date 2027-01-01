"""Front camera, original frame-79 review crop. Rendering and scores stay frozen."""
from pathlib import Path
import os,sys,json
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import accept
sys.path.insert(0,str(H.parent/'s1_finish25_20270101'))
import handoff as h
def main(verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    base,_=accept.init()
    e=accept.e;sc=accept.sc
    X=accept.X
    record=e.read(H/'results.json')
    sources={k:base['sources'][k] for k in ['G10','Omni40']}
    for tag,root,expected in [('F25',accept.N/'F25',e.read(X.parent/'finish25/done.json')),
                              ('V10',X/'V10',record['done'])]:
        manifest=e.read(root/'manifest.json')
        assert e.sha(root/'manifest.json')==expected['manifest'] and manifest['checkpoint']==expected['checkpoint']
        assert manifest['optimizer_updates']==0
        sources[tag]=(root,manifest['files'])
    key=(79,'CAM_FRONT')
    data=sc.cv.frame(base['scene'],sources,key)
    order=['real','G10','V10','F25','Omni40']
    assert set(data)==set(order)
    frame='block_070_079.json'
    pin=e.read(X/'score/summary.json')['provenance']['blocks'][frame]
    b=json.loads(h.checked(X/'score'/frame,pin))
    assert [r['gt_rgb'] for r in b['frames'] if (r['raw'],r['camera'])==key]==[e.digest(data['real'].tobytes())]
    crop=(630,420,330,220)
    x,y,w,t=crop
    rgb=h.np.hstack([data[k][y:y+t,x:x+w] for k in order])
    assert rgb.shape==(220,1650,3)
    ok,png=h.cv2.imencode('.png',rgb[:,:,::-1],[h.cv2.IMWRITE_PNG_COMPRESSION,5]);assert ok
    h.publish(X/'cards/front79.png',png.tobytes(),verify)
    out=dict(camera=key[1],raw=key[0],rect=crop,order=order,sha256=e.digest(png.tobytes()),
             script=e.sha(Path(__file__)),inputs={k:e.digest(data[k].tobytes()) for k in order})
    h.publish(H/'front79.json',(json.dumps(out,separators=(',',':'),sort_keys=True)+'\n').encode(),verify)
    print('FRONT_79',out['sha256'])
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    main(bool(sys.argv[1:]))
