"""Enumerate the intersection of the native S1 split and the rig's timing restrictions."""
from pathlib import Path
import sys,json,hashlib,math
from binding import digest
A=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(A/'teacher/query'))
from view_query import VIEWS_SHA,CAMERAS
def candidates():
    r=Path('/root/autodl-tmp/_wsjob')/A.name/'road/runtime'
    views=Path(json.loads((r/'config_C.json').read_bytes())['front3_views'])
    assert digest(views)==VIEWS_SHA
    by={(v['raw'],v['camera']):v for v in json.loads(views.read_bytes())}
    assert len(by)==597
    fit=[t for t in range(199) if t%5!=4]
    calib=[t for t in fit if all(by[t,c]['train'] for c in CAMERAS.values())]
    anchors={}
    for t in calib:
        support={t}
        for c in CAMERAS.values():
            z=min(198,max(0,(by[t,c]['model_timestamp']+1.98)/.02))
            support.update([math.floor(z),math.ceil(z)])
        if support.issubset(fit):anchors[str(t)]=sorted(support)
    assert anchors['77']==[77,78] and [len(fit),len(calib),len(anchors)]==[160,140,105]
    return dict(fit=len(fit),held=199-len(fit),calibration_train=len(calib),available=len(anchors),
        pose_sources=anchors,views_sha256=VIEWS_SHA,source=digest(__file__))
if __name__=='__main__':
    d=candidates()
    (A/'records/anchors.json').write_text(json.dumps(d,indent=1)+'\n')
    print(d['available'],d['pose_sources']['77'])
