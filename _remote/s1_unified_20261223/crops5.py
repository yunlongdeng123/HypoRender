"""Small inspection crops, preselected by LiDAR visibility on held-out times only."""
from paired5 import *
cases=[(49,'FR','a17'),(89,'FR','a3'),(119,'LF','a10'),(184,'LF','a19')]

def extract():
    folder=g/'figures'
    folder.mkdir(exist_ok=True)
    old={(x['raw'],x['camera']):x['images']['legacy'] for x in read(dest/'inputs.json')['rows']}
    all_images={(x['raw'],x['camera']):x['images'] for x in read(out/'score/inputs.json')['rows']}
    meta=[]
    for i,pair,label in cases:
        a=next(k for k,v in geom.aliases.items() if v==label)
        z=m.Z/f'motion/{i:03d}.npz'
        assert sha(z)==read(m.Z/'motion/index.json')['rows'][i]['sha256']
        with np.load(z) as pack: pts=pack[pair]
        sel=pts[pts[:,4]==a,:4]
        assert len(sel)>=30
        cams=[2,1] if pair=='LF' else [1,3]
        if pair=='LF':sel=sel[:,[2,3,0,1]]
        routes=['real','legacy','updated','native','omni']
        w,h,sep=288,192,8
        sheet=Image.new('RGB',(w*2+sep,len(routes)*h),(12,16,22))
        roi={}
        for j,num in enumerate(cams):
            c=m.CAM[num]
            mapping=dict(all_images[i,c],legacy=old[i,c])
            x0=832-w if j==0 else 0
            y0=int(np.clip(round(np.median(sel[:,2*j+1])-h/2),0,480-h))
            box=(x0,y0,x0+w,y0+h)
            roi[c]=box
            for r,method in enumerate(routes):
                record=mapping[method]
                assert sha(record['path'])==record['sha256']
                with Image.open(record['path']) as im:
                    sheet.paste(im.crop(box),(j*(w+sep),r*h))
        path=folder/f'{i:03d}_{label}.png'
        sheet.save(path)
        meta.append(dict(raw=i,actor=label,pair=pair,crops=roi,samples=len(sel),rows=routes,file=path.name,sha256=sha(path)))
    save(folder/'crops.json',meta)

if __name__=='__main__':extract()
