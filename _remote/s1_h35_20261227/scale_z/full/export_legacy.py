"""Final 199-timestamp physical-camera readout at the legacy convention. No refit, no optimizer."""
import sys,ast,time,os,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'views'))
import capture as c
from capture import sha,save,read,np,z,cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
applysrc=c.f.BASE/'appearance/post.py'
resize=z.W/'S1_front3_recam199_20261211/recam/prepare_inputs.py'
out=z.J/'scale_z/full'
def extract(p,name):
    tree=ast.parse(p.read_bytes())
    f,=[q for q in tree.body if isinstance(q,ast.FunctionDef) and q.name==name]
    ns=dict(Image=Image,cap=c.n.cap,np=np)
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(p),'exec'),ns)
    return ns[name]
fn=extract(applysrc,'apply')
resize832=extract(resize,'processed')
def predict(row,params,x,t):
    k=z.CAM.index(row['camera'])
    y=fn(row,x,t,params[0],params[1][k])
    assert y.shape==(320,480,3) and np.isfinite(y).all()
    return np.rint(y.clip(0,1)*255).astype('B')
def validate():
    rows,_,params=c.sources()
    assert len(rows)==597
    h=c.f.G/'15k/appearance';count=0
    for i in (4,69,194):
        for cam in z.CAM:
            stem=f'{i:03}_{cam}';row=rows[i,cam]
            arr=c.n.cap.decoded((h/(stem+'.npz')).read_bytes())
            pic=predict(row,params,*arr)
            prior=cv2.imread(str(h/'pred'/(stem+'.png')))[:,:,::-1]
            assert np.array_equal(pic,prior)
            legacy=np.asarray(resize832(Image.fromarray(pic)))
            baseline=cv2.imread(str(c.f.G/'15k/score_color/canvas'/(stem+'.png')))
            assert np.array_equal(legacy,baseline[:,:,::-1])
            count+=1
    pins={k:sha(p) for k,p in dict(code=Path(__file__),apply=applysrc,resize=resize,render=Path(c.n.cap.__file__),
        restore=Path(c.__file__),links=Path(z.__file__),colors=z.FIT,views=z.VIEWS,world=z.BUILD).items()}
    return rows,params,dict(pins=pins,checked=count,calibration_from=z.H15,views=len(rows))
def write(row,params,frame):
    key=f"{row['raw']:03}_{row['camera']}.png"
    im=predict(row,params,*frame)
    path=out/'canvas'/key
    img=resize832(Image.fromarray(im))
    assert img.size==(832,480)
    if not path.exists():img.save(path,compress_level=1)
    assert Image.open(path).tobytes()==img.tobytes()
    return key,sha(path),hashlib.sha256(im.tobytes()).hexdigest()
def run():
    import torch,shutil
    torch.set_num_threads(1)
    folder=z.J/'scale_z/35000'
    proof=read(folder/'receipt.json')
    assert proof['last']==35000 and proof['kind']=='formal' and proof['evaluation']==sha(folder/'eval/manifest.json')
    checkpoint=folder/'run/complete_035000.pt'
    assert c.f.verify(checkpoint,35000)['sha256']==proof['sha256']
    start=time.monotonic()
    rows,params,check=validate()
    assert check==read(here/'preflight.json')
    assert shutil.disk_usage(z.J).free>1_200_000_000
    (out/'canvas').mkdir(exist_ok=True,parents=True)
    work=out/('setup_'+str(os.getpid()))
    work.mkdir()
    b,tags,phase=c.restore(checkpoint,35000,work)
    files={};pixels={};fifo=[]
    def collect():
        k,h,p=fifo.pop(0).result()
        assert k not in files
        files[k]=h;pixels[k]=p
        if len(files)%60==0:print(len(files),round(time.monotonic()-start,1),flush=True)
    with torch.no_grad(),phase(True,'full_legacy_199'),ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(199):
            for cam in z.CAM:
                row=rows[i,cam]
                frame=c.n.cap.frame(b,row)
                fifo.append(pool.submit(write,row,params,frame))
                if len(fifo)>=5:collect()
        while fifo:collect()
    assert len(files)==597 and len(list((out/'canvas').glob('*.png')))==597
    assert all(sha(out/'canvas'/k)==v for k,v in files.items())
    info=dict(views=len(files),files=files,checkpoint=proof['sha256'],step=35000,source=sha(__file__),
       preflight=check,seconds=time.monotonic()-start,optimizer_updates=0,train=160,held=39,
       native_pixel_sha256=pixels,world=z.PINS[z.BUILD],resolution=[480,320],canvas=[832,480],calibration=z.H15)
    save(out/'manifest.json',info)
    save(here/'capture_receipt.json',dict(manifest=sha(out/'manifest.json'),directory=str(out),
         **{k:v for k,v in info.items() if k not in ('files','native_pixel_sha256')}))
    print('FULL_CAPTURE_PASS',info['views'],info['seconds'],flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['check']:
        _,_,d=validate()
        save(here/'preflight.json',d)
        print('checked',d['checked'])
    else:
        assert sys.argv[1:]==['render']
        with c.e.slot():run()

