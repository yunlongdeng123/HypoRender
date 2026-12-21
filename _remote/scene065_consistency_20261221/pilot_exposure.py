from geometry import *
from evaluate import frames,catalog,load_image
from PIL import Image
base=D/'generation/qwen_full'
out=D/'review/clip'
def main():
    data=read(base/'clip/outputs.json')
    require(data['stage']=='clip' and len(data['rows'])==39,'short clip')
    matches={(r['raw'],r['camera']):r for r in data['rows']}
    book,extra=catalog([])
    prior=read(base/'four/outputs.json')
    for p in prior['rows'][:3]:
        q=matches[45,p['camera']]
        require(p['frame_rgb_sha256']==q['frame_rgb_sha256'] and
                Image.open(p['rgba']).tobytes()==Image.open(q['rgba']).tobytes(),'pilot changed')
    rows=[]
    for i in SETS['clip']:
        images=frames(book,extra,i)
        for c in (2,1,3):
            ims=images[c]+[load_image(matches[i,CAM[c]],'frame_')]
            mat=np.stack(ims,0)
            rgb=mat[:,:,:,::-1].mean((1,2),dtype='d')
            y=(rgb@np.array([.299,.587,.114])).tolist()
            rows.append(dict(raw=i,camera=CAM[c],rgb=rgb.tolist(),y=y))
    # Curvature over triplets. Same framing and weights for all four branches.
    for r in rows:
        i=r['raw']
        if i in (39,51):continue
        x=np.array([v['y'] for v in rows if abs(v['raw']-i)<=1 and v['camera']==r['camera']])
        r['deviation']=(x[1]-.5*(x[0]+x[2])).tolist()
        if i==49: print(r['camera'],np.round(x,2).tolist(),np.round(r['deviation'],2))
    save(out/'exposure.json',dict(routes=['real','native','recam','qwen'],formula='mean Rec601 encoded luma, center minus mean of neighbours',
         raw045_replay_rgb_rgba_matches=3,rows=rows,source=sha(check(base/'clip/outputs.json')),script=sha(check(__file__))))
if __name__=='__main__':main()
