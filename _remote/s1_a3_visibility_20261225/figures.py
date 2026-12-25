"""Small, selected side-by-side diagnostics, without exporting raw tensors."""
from measure import *
from PIL import Image
def main():
    logs=[read(REC/(i+'.json')) for i in read(REC/'probe_scores.json')['logs']]
    prep=read(REC/'pre.json'); folder=H/'figures';folder.mkdir(exist_ok=True)
    entries=[]
    for i in FOUR+[134]:
        images=[]
        for k in ([2,1,3] if i in FOUR else [3]):
            v=load(i,k,prep,logs)
            alpha=np.uint8((v['a3'].clip(0,1)*255).round())
            visible=cv2.applyColorMap(alpha,cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
            rays=v['rays']
            x,y,z,o,beam=rays.T
            x=x.astype(int);y=y.astype(int)
            mask=v['added'][y,x]&(o==0)
            ico=(v['gt']*.35).astype('B')
            for sel,col in [(mask,(64,212,233)),(mask&(v['front_lower']>=.1),(245,181,50)),(mask&(v['front_lower']>=.5),(255,64,90))]:
                ico[y[sel],x[sel]]=col
            for x1,y1,_,_ in v['common']:
                ico[int(y1),int(x1)]=(105,255,133)
            images.append([v['gt'],v['keep'],v['mute'],v['delete'],visible,ico,v['static'],v['contribution']])
        result=np.vstack([np.hstack(row) for row in zip(*images)])
        fn=folder/f'raw{i:03}.png'
        Image.fromarray(result).save(fn)
        entries.append(dict(file=fn.name,raw=i,height=result.shape[0],width=result.shape[1],sha256=sha(fn),bytes=fn.stat().st_size))
    save(REC/'figures.json',entries)
if __name__=='__main__':main()

