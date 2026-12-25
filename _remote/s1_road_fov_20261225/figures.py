"""Curated offline comparison sheets. No rendered image sequence enters the repository."""
from gap import *
panel_cases=[(4,'left'),(39,'left'),(119,'front'),(119,'right'),(134,'right'),(194,'right')]
def make(full):
    folder=D/('figures' if full else 'diagnostic')
    folder.mkdir(exist_ok=True)
    sheets=[]
    for raw,view in panel_cases:
        c=report['source']['cameras'][view]
        v=views[raw,c]
        s=np.load(v['semantic'])
        masks=selections(v)
        def rgb(path):return np.array(Image.open(path).convert('RGB'))
        gt=rgb(v['image'])
        fn=f'{raw:03d}_{c}.png'
        fov=rgb(W/'s1_ablate_20261223/fov/job/holdout/pred'/fn)
        omni=rgb(W/old.name/'omni5'/f'{raw:03d}_{view}.png')
        overlay=gt.copy()
        for m,tint in [(s==8,[73,231,178]),(s==10,[76,150,242]),(masks['removed'],[255,93,72]),(masks['box_road'],[243,184,47])]:
            overlay[m]=np.rint(.34*gt[m]+.66*np.array(tint)).astype('B')
        if not full:
            tiles=[gt,fov,omni,overlay]
            if (raw,view) not in [(39,'left'),(119,'front'),(134,'right')]:continue
        else:
            new=rgb(D/'road/job/holdout/pred'/fn)
            tiles=[gt,fov,new,omni,overlay]
            if view=='right':tiles.append(rgb(D/'road/job/holdout/delete'/fn))
        out=folder/f'{raw:03d}_{view}.png'
        block=np.concatenate(tiles,1)
        assert block.shape==(320,len(tiles)*480,3)
        Image.fromarray(block).save(out)
        assert np.array_equal(rgb(out),block)
        sheets.append(dict(raw=raw,view=view,file=out.name,sha256=sha(out),count=len(tiles),size=out.stat().st_size))
    if full:save(A/'records/figures.json',sheets)
    else:
        Image.fromarray(np.concatenate([rgb(folder/r['file']) for r in sheets])).resize((1280,640),Image.Resampling.BILINEAR).save(folder/'sample.png')
if __name__=='__main__':make('--full' in sys.argv)
