"""ST-P3 nuScenes camera geometry, with the benchmark's exact front RGB byte streams."""
import math
from net import D, J, torch, np, sha, check, json, hashlib
import cv2
from PIL import Image
from torchvision.transforms import ToTensor, Normalize
from stp3.utils.geometry import mat2pose_vec, pose_vec2mat, resize_and_crop_image, update_intrinsics

ORDER=('front_left','front','front_right','back_left','back','back_right')
INPUT=D.parent/'inputs.json'
REAR=J/'uniad/rear.json'
TO_TENSOR=ToTensor()
NORM=Normalize([.485,.456,.406],[.229,.224,.225])

def source():
    check(sha(INPUT)=='879c80b20c3ecc0cf12c76525837d31c08deb16b083154cb096070454c261791','history changed')
    check(sha(REAR)=='ab5722847e21a69b600dd7f3de1428d19643606b480dec96c54bc26ce3e3a8b2','black rig')
    rows=json.loads(INPUT.read_bytes())['frames']
    check([x['raw'] for x in rows]==list(range(0,96,5)),'incomplete')
    return rows,json.loads(REAR.read_bytes())['rear']

def flat(row):
    T=np.array(row['T_map_ego'])
    angle=math.atan2(T[1,0],T[0,0])
    c,s=math.cos(angle),math.sin(angle)
    T[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]]
    return T

def camera(row,arm,name,rear,cfg):
    a=cfg.IMAGE
    check((a.ORIGINAL_WIDTH,a.ORIGINAL_HEIGHT,a.TOP_CROP,a.RESIZE_SCALE,a.FINAL_DIM)
          == (1600,900,46,.3,(224,480)), 'preprocess')
    if name.startswith('front'):
        info=row['variants'][arm]['views'][name]
        path=(J/info['path']).resolve()
        check(J in path.parents and sha(path)==info['sha256'],'source png')
        bgr=cv2.resize(cv2.imread(str(path)),(1600,900),interpolation=cv2.INTER_LINEAR)
        check(hashlib.sha256(bgr).hexdigest()==info['bgr'],'UniAD stream')
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        rig=row['rig'][name]
        sx,sy=1600/480,900/320
        K=np.array([[sx,0,.5*(sx-1)],[0,sy,.5*(sy-1)],[0,0,1]]) @ rig['K']
        e=np.linalg.inv(flat(row)) @ rig['T_map_camera']
        check(e[0,2]>.35 and abs(e[2,2])<.2,'front optical z')
    else:
        im=Image.new('RGB',(1600,900))
        rec=rear['CAM_'+name.upper()]
        g=rec['intrinsic']
        check((g['W'],g['H'])==(800,450),'rear image')
        K=np.array([[800/math.tan(g['fovx']/2),0,2*g['cx']],
                    [0,450/math.tan(g['fovy']/2),2*g['cy']],[0,0,1]])
        e=np.linalg.inv(flat(row)) @ row['T_map_ego'] @ np.linalg.inv(rec['v2c'])
        check(e[0,2]<0,'rear optical z')
    check(abs(np.linalg.det(e[:3,:3])-1)<.001,'right-handed optical pose')
    im=resize_and_crop_image(im,(480,270),(0,46,480,270))
    k=update_intrinsics(torch.tensor(K,dtype=torch.float32),top_crop=46,
                        scale_width=.3,scale_height=.3)
    return NORM(TO_TENSOR(im)),k,torch.tensor(e,dtype=torch.float32)

def inputs(rows,rear,arm,raw,n,cfg,device):
    check(n in (3,6) and tuple('CAM_'+x.upper() for x in ORDER)==tuple(cfg.IMAGE.NAMES),'camera order')
    w=rows[raw//5-2:raw//5+1]
    check([x['raw'] for x in w]==[raw-10,raw-5,raw],'history')
    T=np.array([f['T_map_ego'] for f in w])
    rel=np.linalg.inv(T[1:]) @ T[:-1]
    rel=torch.from_numpy(rel).float()
    motion=mat2pose_vec(rel)
    check((pose_vec2mat(motion)-rel).abs().max()<1e-5,'ego motion')
    motion=torch.cat([motion,torch.zeros(1,6)])
    z=[list(zip(*(camera(r,arm,v,rear,cfg) for v in ORDER[:n]))) for r in w]
    data=[torch.stack([torch.stack(x[j]) for x in z]) for j in range(3)]+[motion]
    h=hashlib.sha256()
    for x in data:
        check(torch.isfinite(x).all(),'finite model input')
        h.update(x.contiguous().numpy())
    return [x.unsqueeze(0).to(device) for x in data],h.hexdigest()
