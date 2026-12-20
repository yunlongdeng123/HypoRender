"""Frozen observations only. No world boxes or labels enter this process."""
import argparse
import time
from net import D,sha,check,rss,torch,np,json,load_model
from views import inputs,source,ORDER,INPUT,REAR,cv2
PROBES=[45,60,75,95]

def stream(model):
    """Split independent camera/2D batches only. Keep all recurrent and temporal steps."""
    check(not model.training,'eval only')
    encoder=model.encoder.forward
    def images(x):
        return tuple(torch.cat(t) for t in zip(*(encoder(y) for y in x.split(1))))
    model.encoder.forward=images
    def split2d(fn):
        def run(x):
            return torch.cat([fn(y) for y in x.split(1)])
        return run
    future=model.future_prediction
    for block in [future.res_blocks1,*future.res_blocks]:
        block.forward=split2d(block.forward)
    # Decoder reshapes B,T into independent 2D samples. Current-only readout;
    # retain all three observed times because hdmap indexes step n_present-1.
    decoder=model.decoder.forward
    def present(x):
        return decoder(x[:,:model.receptive_field].contiguous())
    model.decoder.forward=present

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['actual','native','clean','nine'],default='actual')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--cams',type=int,choices=[3,6],default=3)
    p.add_argument('--phase',choices=['probe','sequence','check','pair'],default='probe')
    p.add_argument('--batch',choices=['stream','original'],default='stream')
    return p.parse_args()

def save(p,data):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    q.replace(p)

def main():
    args=arguments()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows,rear=source()
    model,info=load_model(args.device)
    if args.batch=='stream':
        stream(model)
    info.update(args=vars(args),cameras=ORDER[:args.cams],raw_history=[-10,-5,0],
                rear='black' if args.cams==6 else 'omitted',
                bev='row increases forward, column increases left, origin rear axle, cell centers -49.75 + 0.5 * index',
                inputs=sha(INPUT),rear_calibration=sha(REAR),
                code={n:sha(D/n) for n in ['net.py','views.py','run.py']})
    stem=f'{args.device}_{args.batch}_{args.arm}_{args.cams}'
    path=D/f'{stem}_{args.phase}.json'
    out=D/'arrays'
    out.mkdir(exist_ok=True)
    check(args.arm!='nine' or args.phase=='pair','isolated nine replacement at raw075 only')
    ticks={'probe':PROBES,'sequence':list(range(10,96,5)),'check':PROBES,'pair':[75]}[args.phase]
    probe={}
    if args.phase=='sequence':
        gate=json.loads((D/f'{stem}_probe.json').read_bytes())
        check(gate['ok'] and gate['inputs']==info['inputs'] and gate['code']==info['code'],'probe gate')
        check([s['raw'] for s in gate['steps']]==PROBES,'incomplete gate')
        probe={s['raw']:s for s in gate['steps']}
    steps=[]
    print('READY',stem,args.phase,rss(),flush=True)
    with torch.inference_mode():
        for raw in ticks:
            start=time.perf_counter()
            x,h=inputs(rows,rear,args.arm,raw,args.cams,model.cfg,args.device)
            rec=dict(raw=raw,input=h)
            if args.phase!='check':
                output=model(*x)
                pair=torch.stack([output[name][0,2] for name in ('segmentation','pedestrian')]).float()
                check(pair.shape==(2,2,200,200) and torch.isfinite(pair).all().item(),'invalid logits')
                scores=pair.softmax(1)[:,1].cpu().numpy()
                vehicle,person=pair.argmax(1).bool().cpu().numpy()
                rec.update(vehicle=int(vehicle.sum()),pedestrian=int(person.sum()),
                           occupied=int((vehicle|person).sum()))
                data=out/f'{path.stem}_{raw:03}.npz'
                np.savez_compressed(data,scores=scores,vehicle=vehicle,pedestrian=person)
                rec.update(path=str(data.relative_to(D)),sha256=sha(data))
                if raw in probe:
                    trial=probe[raw]
                    check(trial['input']==h and trial['sha256']==rec['sha256'],'replay drift')
                del output,pair
            rec.update(seconds=round(time.perf_counter()-start,3),rss_MiB=rss())
            steps.append(rec)
            print(raw,rec.get('vehicle'),rec['seconds'],rss(),flush=True)
            save(path,dict(info,steps=steps,ok=raw==ticks[-1],peak_MiB=rss()))
if __name__=='__main__':
    main()
