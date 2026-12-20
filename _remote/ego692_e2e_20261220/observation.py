"""Public sensor boundary. This module never opens a label or future state."""
from pathlib import Path
import hashlib
import json
import numpy as np
import cv2

BASE = Path(__file__).resolve().parent
FRONT = ('FRONT','FRONT_LEFT','FRONT_RIGHT')
BACK = ('BACK','BACK_LEFT','BACK_RIGHT')
STATE = ('ego_pos','ego_rot','linear_velocity','angular_velocity','linear_acceleration')
KEYS = set(STATE) | {'relative_timestamp','current_timestamp','timestamp','ego_steer','scene_token','command','cam_params'}

def load(raw,root=None):
    d = BASE/'packets' if root is None else Path(root)
    item = json.loads((d/('raw%03d.json'%raw)).read_text())
    info = item['state']
    if set(info)!=KEYS or set(info['cam_params'])!=set(FRONT+BACK) or item['raw']!=raw:
        raise ValueError('sensor schema')
    if set(item['rgb']) != set(FRONT) or info['command']!=2:
        raise ValueError('unexpected navigation or cameras')
    images = {}
    for c in FRONT:
        buf = (d/('raw%03d_%s.png'%(raw,c))).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=item['rgb'][c]:
            raise ValueError('image digest')
        images[c] = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf,np.uint8),1),cv2.COLOR_BGR2RGB)
        if images[c].shape!=(900,1600,3): raise ValueError(c)
    for c in BACK:
        images[c] = np.zeros_like(images['FRONT'])
    for k in STATE:
        info[k]=np.array(info[k],dtype=np.float64).reshape(3)
        if not np.isfinite(info[k]).all(): raise ValueError(k)
    for c,cam in info['cam_params'].items():
        if set(cam)!={'K','ego2camera'}: raise ValueError(c)
        for k,size in [('K',3),('ego2camera',4)]:
            cam[k]=np.array(cam[k],np.float32).reshape(size,size)
            if not np.isfinite(cam[k]).all() or np.linalg.det(cam[k])<=0: raise ValueError(k)
    return images,info
