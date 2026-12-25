"""Generate five comparison sheets. Use prior rows plus a3-cap keep and alpha."""
from measure import *
from PIL import Image
def main():
    prep=read(REC/'pre.json'); before=H/'figures';folder=H/'extra';folder.mkdir(exist_ok=True)
    log=read(REC/'c01.json')
    entries=[]
    for obj in read(REC/'figures.json'):
        i=obj['raw'];src=before/obj['file'];assert sha(src)==obj['sha256']
        v=np.asarray(Image.open(src))
        extra=[]
        for k in ([2,1,3] if i in FOUR else [3]):
            d=load(i,k,prep,[log])
            alpha=np.uint8((d['a3'].clip(0,1)*255).round())
            visible=cv2.applyColorMap(alpha,cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
            extra.append([d['keep'],visible])
        result=np.vstack([*[np.hstack(row) for row in zip(*extra)]])
        fn=folder/obj['file'].replace('raw','cap')
        Image.fromarray(result).save(fn)
        entries.append(dict(file=fn.name,raw=i,height=result.shape[0],width=result.shape[1],sha256=sha(fn),bytes=fn.stat().st_size))
    save(REC/'extra.json',entries)
if __name__=='__main__':main()

