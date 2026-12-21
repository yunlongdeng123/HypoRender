"""CPU-only pilot check. Optical flow from 35K is shared by every route."""
from geometry import *
from evaluate import frames, catalog, load_image
from control import interp
import argparse
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)
def diagnostics(prev,now):
    # Compare residuals on identical tracks. No flow from an edited output.
    a,b=[cv2.cvtColor(x[1],cv2.COLOR_BGR2GRAY) for x in (prev,now)]
    grid=np.indices(a.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()
    flow=lambda a,b:cv2.calcOpticalFlowFarneback(a,b,None,.5,4,19,4,7,1.5,0)
    remap=lambda x,y:cv2.remap(x,y,None,cv2.INTER_LINEAR)
    xy=grid+flow(a,b)
    valid=((xy>=1)&(xy<[830,478])).all(2)&(np.linalg.norm(xy+remap(flow(b,a),xy)-grid,axis=-1)<=1.)
    require(valid.mean()>.3,'flow coverage')
    diff=np.stack([remap(y,xy)[valid].astype('f')-x[valid].astype('f') for x,y in zip(prev,now)],0)
    return dict(coverage=float(valid.mean()),rgb_abs=np.abs(diff).mean((1,2),dtype='d').tolist(),
        change_vs_35k=np.abs(diff-diff[1:2]).mean((1,2),dtype='d').tolist(),
        temporal_error_vs_real=np.abs(diff-diff[:1]).mean((1,2),dtype='d').tolist())

def run(stage,base=False):
    from geometry import D
    root=D/'generation/qwen_full'/stage
    out=D/'review'/stage
    book,extras=catalog([])
    keys={}
    if not base:
        ins=read(out/'inspect.json')
        require(ins['complete'] and [x['raw'] for x in ins['frames']]==SETS[stage],'inspection')
        rows=read(root/'outputs.json')['rows']
        keys={(r['raw'],r['camera']):r for r in rows}
        require(len(keys)==len(rows)==3*len(SETS[stage]),'triplets')
    prev=None
    temporal=[]
    crops=[]
    short=[]
    for j,i in enumerate(SETS[stage]):
        ims=frames(book,extras,i)
        if not base:
            for c,cam in CAM.items():
                r=keys[i,cam]
                require(book[i,cam][0]['condition']['sha256']==r['source_condition_sha256'],'source')
                ims[c].append(load_image(r,'frame_'))
            with np.load(D/f'motion/{i:03}.npz') as geo:
                for u in ins['frames'][j]['units']:
                    p=geo[u['pair']]
                    p=p[[aliases.get(int(l),'static')==u['group'] for l in p[:,4]]]
                    require(len(p)==u['n'] and sha(p[:,6].astype('<i4').tobytes())==u['beams'],'support change')
                    s=2 if u['pair']=='LF' else 3
                    d=np.stack([interp(x,p[:,:2])-interp(y,p[:,2:4]) for x,y in zip(ims[1],ims[s])])
                    u['real_delta_error']=np.abs(d-d[:1]).mean((1,2)).tolist()
        if stage=='clip':
            if prev is not None:
                for c in [2,1,3]:
                    temporal.append(dict(raw=i,camera=CAM[c],**diagnostics(prev[c],ims[c])))
            if not base:
                # Crop fixed right/front border containing the co-visible part of a17.
                cells=[np.hstack([ims[1][k][290:480,696:],ims[3][k][290:480,:136]]) for k in [1,3,0]]
                crop=np.vstack(cells)
                cv2.putText(crop,str(i),(5,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(100,255,250),1,cv2.LINE_AA)
                crops.append(cv2.copyMakeBorder(crop,2,2,2,2,cv2.BORDER_CONSTANT))
                if j in (0,3,6,9,12):
                    shot=np.vstack([np.hstack([ims[c][k] for c in (2,1,3)]) for k in (1,3)])
                    short.append(cv2.resize(shot,(936,360),interpolation=cv2.INTER_AREA))
            prev=ims
    if not base:
        save(out/'controlled.json',ins)
    if stage=='clip':
        if not base:
            for name,raw in [('a17',np.vstack([np.hstack(crops[:7]),np.hstack([*crops[7:],np.zeros_like(crops[0])])])),('views',np.vstack(short))]:
                require(cv2.imwrite(str(out/(name+'.jpg')),raw,[cv2.IMWRITE_JPEG_QUALITY,94]),name)
        avg={k:np.mean([r[k] for r in temporal],axis=0).tolist() for k in ('coverage','rgb_abs','temporal_error_vs_real','change_vs_35k')}
        require(len(temporal)==36,'coverage')
        print(avg)
        if not base:
            save(out/'temporal.json',dict(method='35K Farneback, FB <=1px, RGB MAE',observations=temporal,avg=avg,
                script=sha(check(__file__)),input_sha256=sha(check(root/'outputs.json')),routes=['real','native','recam','qwen'],
                sheets={k:sha(check(out/k)) for k in ['a17.jpg','views.jpg']}))
    if not base:
        for is_static in (False,True):
            labels=[r for f in ins['frames'] for r in f['units'] if (r['group']=='static')==is_static and r['n']>=30]
            print('static' if is_static else 'vehicles',len(labels))
            for k in ('mae','real_delta_error'):
                print(k,np.round(np.mean([u[k] for u in labels],axis=0),4))
            shifts=[r['shift']['estimates'] for r in labels if r['shift'] and 'estimates' in r['shift']]
            if shifts:
                common=[r for r in shifts if all(u['ok'] for u in r)]
                print('position',len(shifts),np.sum([[u['ok'] for u in row] for row in shifts],0),len(common))
                if common:print(np.round(np.mean([[u['px'] for u in row] for row in common],0),4))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['clip','four'])
    parser.add_argument('--baseline-check',action='store_true')
    opts=parser.parse_args()
    run(opts.stage,opts.baseline_check)

