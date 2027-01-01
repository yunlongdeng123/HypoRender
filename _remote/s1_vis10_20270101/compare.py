"""Four aligned crops from the exact native images used for scoring."""
import sys,os,io,json
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import accept
sys.path.insert(0,str(H.parent/'s1_finish25_20270101'))
import handoff as h
def main(verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    base,_=accept.init()
    X=accept.X
    e=accept.e
    sc=accept.sc
    scores=e.read(X/'score/summary.json')
    record=e.read(H/'results.json')
    assert record['receipts']['summary']==e.sha(X/'score/summary.json')
    assert record['done']['checkpoint']==scores['provenance']['contract']['checkpoint']
    sources={k:base['sources'][k] for k in ['G10','Omni40']}
    sources['V10']=(X/'V10',e.read(X/'V10/manifest.json')['files'])
    sheets={}
    for card in record['cards']:
        i,c=key=card['raw'],card['camera']
        label=f"{card['actor']}_{i}"
        filename='match_'+label+'.png'
        data=sc.cv.frame(base['scene'],sources,key)
        assert len(data)==4 and set(data)=={'real','G10','V10','Omni40'}
        ix=10*(i//10)
        block=f"block_{ix:03}_{min(198,ix+9):03}.json"
        doc=json.loads(h.checked(X/'score'/block,scores['provenance']['blocks'][block]))
        assert [m['gt_rgb'] for m in doc['frames'] if m['raw']==i and m['camera']==c]==[e.digest(data['real'].tobytes())]
        x,y,w,t=card['rect']
        roi=h.np.s_[2*y:2*(y+t),2*x:2*(x+w)]
        # V10 in the primary sheet is the identity export. Check its match
        # to the original render. Display the original score inputs here.
        source_name=label+'.png'
        raw=h.checked(X/'cards'/source_name,card['media'][source_name])
        sheet=h.cv2.imdecode(h.np.frombuffer(raw,'u1'),1)[:,:w*2,::-1]
        delta=h.np.abs(sheet.astype('i2')-data['V10'][roi])
        panels=h.np.hstack([data[k][roi] for k in ('real','G10','V10','Omni40')])
        ok,png=h.cv2.imencode('.png',panels[:,:,::-1],[h.cv2.IMWRITE_PNG_COMPRESSION,5])
        assert ok and panels.shape==(2*t,8*w,3)
        h.publish(X/'cards'/filename,png.tobytes(),verify)
        sheets[filename]=dict(sha256=e.digest(png.tobytes()),edit_max=int(delta.max()),rect=card['rect'],
                              inputs={k:e.digest(v.tobytes()) for k,v in data.items()})
    assert len(sheets)==4
    output=dict(views=sheets,source=e.sha(H/'results.json'),script=e.sha(Path(__file__)))
    h.publish(H/'comparison.json',(json.dumps(output,separators=(',',':'),sort_keys=True)+'\n').encode(),verify)
    print('MATCHED',e.sha(H/'comparison.json'),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    main(bool(sys.argv[1:]))
