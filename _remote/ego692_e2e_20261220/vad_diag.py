"""VAD sensitivity probes on identical sensor histories. No labels, scores or retraining."""
from pathlib import Path
import argparse, copy, inspect, json, os, random, time
from unittest.mock import patch

from policy import BASE, SEED, open_model, load, sha, check_plan, np, torch

MODES=('baseline','bgr','pad','rgb_std','rgb_std_pad','bgr_pad','neutral_rear',
       'no_bev','no_delta','no_bev_no_delta')


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--anchors',type=int,nargs='+',default=[70],choices=[70,80,90,96])
    ap.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    seed()
    torch.cuda.reset_peak_memory_stats()
    agent,origin=open_model('vad','cuda')
    model=inspect.getclosurevars(agent.predict_action).nonlocals['model']
    net=model.module
    assert not net.training and net.video_test_mode
    from policy_launcher.vad import dataparser as parser, native_agent as native
    original=copy.deepcopy(net.prev_frame_info)
    assert original['prev_bev'] is None
    norm_rgb=dict(mean=np.float32([123.675,116.28,103.53]),
                  std=np.float32([58.395,57.12,57.375]),to_rgb=False)
    cfg=parser.VAD_IMG_NORM_CFG
    assert cfg['to_rgb'] is False and np.all(cfg['std']==1)
    report=dict(model='vad',device='cuda',seed=SEED,audit=agent.audit,
                script=sha(Path(__file__)),adapter=sha(BASE/'vad/adapter.py'),
                torch=str(torch.__version__),samples=[])
    with torch.no_grad():
        for anchor in a.anchors:
            for mode in a.modes:
                seed()
                net.prev_frame_info=copy.deepcopy(original)
                row=dict(mode=mode,anchor=anchor,steps=[])
                for raw in (anchor-10,anchor-5,anchor):
                    ims,info=load(raw,BASE/'full')
                    if mode.startswith('bgr'):
                        ims={k:im[:,:,::-1].copy() for k,im in ims.items()}
                    normalizer=norm_rgb if mode.startswith('rgb_std') else cfg
                    with patch.object(parser,'VAD_IMG_NORM_CFG',normalizer):
                        data=native.to_device(parser.parse_vad_obs(ims,info),'cuda')
                    assert data['img'].shape==(1,6,3,720,1280)
                    if mode.endswith('pad'):
                        data['img']=torch.nn.functional.pad(data['img'],(0,0,0,16))
                        data['img_metas'][0][0]['img_shape']=[[736,1280,3] for _ in range(6)]
                    if mode=='neutral_rear':
                        assert all(cam.startswith('BACK') for cam in parser.CAMERA_ORDER[3:])
                        data['img'][:,3:].zero_()
                    # Intervene only on the final update. Both arms see the same preceding features.
                    step=dict(raw=raw,packet=sha(BASE/'full'/f'raw{raw:03d}.json'))
                    def hook(module,args,kwargs):
                        can=args[1][0]['can_bus']
                        step['original_delta']=[float(x) for x in (*can[:3],can[-1])]
                        if raw==anchor and mode in ('no_delta','no_bev_no_delta'):
                            can[:3]=0
                            can[-1]=0
                        if raw==anchor and mode in ('no_bev','no_bev_no_delta'):
                            kwargs['prev_bev']=None
                        step['input_delta']=[float(x) for x in (*can[:3],can[-1])]
                        step['has_prev_bev']=kwargs['prev_bev'] is not None
                        return args,kwargs
                    h=net.pts_bbox_head.register_forward_pre_hook(hook,with_kwargs=True)
                    try:
                        start=time.monotonic()
                        out=model(return_loss=False,rescale=True,**data)
                        plan,xy=check_plan(native._decode_traj_from_pts_bbox(out[0]['pts_bbox']),origin)
                        torch.cuda.synchronize()
                        step.update(seconds=time.monotonic()-start,xy=xy.tolist(),native=plan.tolist())
                    finally:
                        h.remove()
                    assert 'has_prev_bev' in step
                    row['steps'].append(step)
                report['samples'].append(row)
                report['peak_mib']=torch.cuda.max_memory_allocated()/2**20
                tmp=a.out.with_suffix('.writing')
                tmp.write_text(json.dumps(report,allow_nan=False,indent=2))
                os.replace(tmp,a.out)
                print(anchor,mode,'end',xy[-1].tolist(),'first',xy[0].tolist(),flush=True)


if __name__=='__main__':
    main()
