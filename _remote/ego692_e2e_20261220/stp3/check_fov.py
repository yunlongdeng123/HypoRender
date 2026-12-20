"""Post-hoc visibility only. This module has no entry point in the sensor or policy pipeline."""
from pathlib import Path
import json, sys
import cv2
import numpy as np

P = Path(__file__).resolve().parent.parent
SEARCH = P.parent / 'ego_ped_search_20261220'
sys.path.insert(0, str(SEARCH))
from read_scene import frames

PED = '9tWcSOmR5vZDNsHHEMTrJA'
SOURCE = '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'


def audit():
    logs = json.loads((SEARCH / 't692/tracks.json').read_text())
    assert logs['sha256'] == SOURCE
    m = next(frames(P/'scene.tfrecord'))
    assert m.context.name == logs['context']
    c = next(c for c in m.context.camera_calibrations if c.name == 1)
    fx,fy,cx,cy,*dist = c.intrinsic
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    # The associated WOD label is a rectangle in the original distorted camera.
    # Sample each edge and project it using the policy input's rectified K.
    rows = []
    for raw in range(70,105):
        packet = json.loads((P/'full'/f'raw{raw:03d}.json').read_text())
        assert packet['source'] == SOURCE and packet['projection'] == 'full-height-v2'
        info = packet['state']
        newK = np.float32(info['cam_params']['FRONT']['K'])
        x0,y0,x1,y1 = logs['frames'][raw]['objects'][PED]['views']['1']
        corners = np.float64([[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]])
        pts = np.linspace(corners[:-1],corners[1:],101).reshape(-1,1,2)
        rectified = cv2.undistortPoints(pts, K, np.array(dist), P=newK).reshape(-1,2)
        dst = (rectified + 0.5)*0.3 - 0.5 - np.array([0.,46.])
        min_xy = dst.min(axis=0)
        max_xy = dst.max(axis=0)
        margin = min(*min_xy, *([479.,223.] - max_xy))
        rows.append({'raw':raw, 'bounds_px':np.round(np.r_[min_xy,max_xy],3).tolist(),
                     'min_margin_px':round(float(margin),3), 'inside': bool(margin>=0),
                     'height_px':round(float(max_xy[1]-min_xy[1]),3)})
    return {'input':'full-height-v2', 'source_sha256':SOURCE, 'camera':'FRONT',
            'id':PED, 'width':480, 'height':224, 'scale':.3, 'crop_top':46,
            'type':'sampled boundary of linked box only, no object recognition test',
            'n':len(rows),'unclipped':sum(r['inside'] for r in rows),
            'min_margin_px': min(r['min_margin_px'] for r in rows),
            'min_height_px': min(r['height_px'] for r in rows),
            'max_height_px': max(r['height_px'] for r in rows), 'rows':rows}


if __name__ == '__main__':
    report = audit()
    Path(__file__).with_name('fov.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print({k:v for k,v in report.items() if k!='rows'})
    print([r for r in report['rows'] if not r['inside']])
