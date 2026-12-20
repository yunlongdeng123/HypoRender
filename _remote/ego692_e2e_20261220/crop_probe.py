"""VAD sensitivity control. Repeat the identical history with the 16:9 centre crop."""
from policy import BASE,check_plan,sha,open_model,torch,np,load,random,SEED
import argparse,json,time
from pathlib import Path

def run(device,output):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model,offset=open_model('vad',device)
    steps=[]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for raw in [60,65,70]:
        old=BASE/'packets'/f'raw{raw:03d}.json'
        new=BASE/'full'/old.name
        a,b=[json.loads(p.read_bytes()) for p in (old,new)]
        for obj in (a,b):
            obj.pop('rgb')
            obj.pop('projection',None)
            for cam in obj['state']['cam_params'].values():cam.pop('K')
        assert a==b
        imgs,info=load(raw)
        K=info['cam_params']['FRONT']['K']
        assert abs(K[0,0]-2071.3932896281076*1600/1920)<.001
        with torch.no_grad():
            start=time.monotonic()
            native,xy=check_plan(model.predict_action(imgs,info),offset)
            steps.append(dict(raw=raw,seconds=time.monotonic()-start,xy=xy.tolist(),native=native.tolist(),
                              full=sha(new),crop=sha(old)))
            print(raw,xy[-1],flush=True)
    with output.open('x') as f:
        json.dump(dict(model='vad',seed=SEED,device=device,steps=steps,variant='center crop and matched K',
                      adapter=sha(BASE/'vad/adapter.py'),script=sha(Path(__file__))),f,allow_nan=False,indent=2)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('out',type=Path)
    a=ap.parse_args()
    run(a.device,a.out)
