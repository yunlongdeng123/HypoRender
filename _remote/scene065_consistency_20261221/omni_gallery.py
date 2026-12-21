"""Build seven small paired-view sheets at the baseline's exact crop coordinates."""
from omni_map import *
def main():
    out=O/'all'
    m=read(out/'inputs.json')
    require(m['routes']==ROUTES,'routes')
    front={(x['raw'],x['camera']):x for x in m['rows']}
    fixed=read(D/'evidence/gallery.json')
    order=[0,1,4,2,3]
    root=D/'evidence/omni'
    root.mkdir(exist_ok=True)
    result={}
    for f,r in fixed.items():
        prior=Image.open(io.BytesIO(check(D/'evidence'/f,r['sha256'])))
        sheet=Image.new('RGB',(500,1036),(20,20,20))
        for j,k in enumerate(order):
            for u,loc in enumerate(r['locations']):
                entry=front[r['raw'],loc['cam']]['images'][ROUTES[k]]
                image=Image.open(io.BytesIO(check(entry['path'],entry['sha256'])))
                x,y=loc['origin']
                sheet.paste(image.crop((x,y,x+248,y+204)),(u*252,j*208))
            if k<3:require(prior.crop((0,k*208,500,k*208+204)).tobytes()==sheet.crop((0,j*208,500,j*208+204)).tobytes(),'cropping')
        fn=root/f
        if not fn.exists():sheet.save(fn)
        require(sheet.tobytes()==Image.open(fn).tobytes(),'fixed pixels')
        result[f]={**r,'baseline':r['sha256'],'sha256':sha(check(fn))}
    a=out/'crops.json'
    once(a,dict(source=sha(check(out/'inputs.json')),script=sha(check(__file__)),pairs=result,routes=[ROUTES[k] for k in order]))
    print('CROPS',len(result),sha(check(a)))
if __name__=='__main__':main()
