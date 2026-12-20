"""Cold VAD control for exactly the same raw070 sensor packet."""
from policy import BASE,check_plan,sha,open_model,torch,np,load,random,SEED
from pathlib import Path
import argparse,json,time

def run(device,output):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model,offset=open_model('vad',device)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    inputs=BASE/'full'
    imgs,info=load(70,inputs)
    with torch.no_grad():
        start=time.monotonic()
        native,xy=check_plan(model.predict_action(imgs,info),offset)
        row=dict(raw=70,seconds=time.monotonic()-start,xy=xy.tolist(),native=native.tolist(),
                 packet=sha(inputs/'raw070.json'))
        print(xy[-1],flush=True)
    with output.open('x') as f:
        json.dump(dict(model='vad',seed=SEED,device=device,steps=[row],variant='no history',
                      adapter=sha(BASE/'vad/adapter.py'),script=sha(Path(__file__))),f,allow_nan=False,indent=2)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('out',type=Path)
    a=ap.parse_args()
    run(a.device,a.out)
