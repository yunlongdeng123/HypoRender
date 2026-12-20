"""StreetWorld VAD-Base. Frozen replay with the native detection head exposed."""
import gc
import hashlib
import json
import os
import resource
import sys
import types

import numpy as np
import torch

from views import ARMS, D, prepare, replay, setup, sha, signature, write_json

CHECKPOINT = D/'VAD/ckpts/VAD_base.pth'
WEIGHT = '4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4'
MODEL_COMMIT = '1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8'
POLICY_COMMIT = 'fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95'


def source_digest():
    h = hashlib.sha256()
    for root in [D/'official', D/'VAD/projects']:
        for p in sorted(root.rglob('*.py')):
            h.update(str(p.relative_to(D)).encode())
            h.update(bytes.fromhex(sha(p)))
    return h.hexdigest()


def build():
    assert sha(CHECKPOINT) == WEIGHT
    for key, typ in [('float',float), ('int',int), ('bool',bool), ('complex',complex), ('object',object)]:
        if key not in np.__dict__:
            setattr(np, key, typ)
    from policy_launcher.vad import loader
    import mmcv.ops
    # The VAD box wrapper imports this legacy name. Inference does not query LiDAR points.
    compat = types.ModuleType('mmdet3d.ops.roiaware_pool3d')
    compat.points_in_boxes_gpu = mmcv.ops.points_in_boxes_part
    sys.modules[compat.__name__] = compat
    loader.cleanup_mmcv_registries()
    import policy_launcher.vad.vad_ext
    import mmdet
    import mmdet3d
    os.chdir(D/'VAD')
    try:
        cfg = loader.Config.fromfile('projects/configs/VAD/VAD_base_stage_2.py')
        assert not cfg.get('fp16') and cfg.model.video_test_mode
        cfg.model.pretrained = None
        cfg.model.train_cfg = None
        cfg.model.type = 'VADNative'
        model = loader.build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    finally:
        os.chdir(D)
    ck = torch.load(str(CHECKPOINT), map_location='cpu', mmap=True, weights_only=True)
    meta = ck['meta']
    norm = 'mean=[103.53, 116.28, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False'
    assert norm in meta['config'] and 'scales=[0.8]' in meta['config']
    assert list(meta['CLASSES']) == list(cfg.class_names)
    model.CLASSES = meta['CLASSES']
    model.PALETTE = meta.get('PALETTE')
    model.load_state_dict(ck['state_dict'], strict=True)
    current = model.state_dict()
    assert set(current) == set(ck['state_dict'])
    for key, t in current.items():
        assert torch.equal(t, ck['state_dict'][key]), key
    info = dict(model='VAD-Base', native='VADNative', model_commit=MODEL_COMMIT, 
                policy_commit=POLICY_COMMIT, sha256=WEIGHT, bytes=CHECKPOINT.stat().st_size, 
                strict=True, keys_exact=len(current), epoch=meta['epoch'], classes=model.CLASSES, 
                params=sum(p.numel() for p in model.parameters()), 
                checkpoint_normalization=norm, scale=.8, config_normalization=cfg.img_norm_cfg,
                torch=torch.__version__, mmcv=mmcv.__version__, mmdet=mmdet.__version__,
                mmdet3d=mmdet3d.__version__, source_tree=source_digest())
    del ck, meta
    gc.collect()
    for key, t in current.items():
        if t.is_floating_point():
            for chunk in t.reshape(-1).split(262144):
                assert torch.isfinite(chunk).all(), key
    info['finite'] = True
    del current
    model = loader.fuse_conv_bn(model).eval().requires_grad_(False)
    return model, info


def decode(head, inp, outputs):
    preds = head.bbox_coder.decode(outputs)[0]
    boxes = preds['bboxes'].detach().cpu()
    assert boxes.ndim == 2 and boxes.shape[1] == 9 and torch.isfinite(boxes).all()
    # Convert center z to MMDet3D LiDARInstance3DBoxes tensor origin, like VAD.get_bboxes().
    boxes[:,2] -= boxes[:,5] * .5
    return [dict(box=b, label=int(k), score=float(s), id=None)
            for b,k,s in zip(boxes.tolist(), preds['labels'].tolist(), preds['scores'].tolist())]


def plan(pts):
    command = pts['ego_fut_cmd'].detach().cpu().reshape(-1)
    assert tuple(command.tolist()) == (0.,0.,1.)
    offsets = pts['ego_fut_preds'].detach().cpu().float().numpy()[command.argmax().item()]
    assert offsets.shape == (6,2) and np.isfinite(offsets).all()
    return np.cumsum(offsets,axis=0).tolist()


def test_decoder(model):
    # Synthetic tensor only. No detection or driving metric may be derived from this test.
    cls = torch.full((1,1,100,10), -40.)
    cls[0,0,0,0] = 1.
    box = torch.zeros(1,1,100,10)
    box[0,0,0,0:2] = torch.tensor([1.,8.])
    box[...,7] = 1.
    box[...,5] = np.log(2.)
    tr = torch.zeros(1,1,100,72)
    records = decode(model.pts_bbox_head, (), dict(all_cls_scores=cls, all_bbox_preds=box,
                                                  all_traj_preds=tr))
    assert len(records)==100 and records[0]['box'][:3]==[1.,8.,-1.]
    assert records[0]['label']==0 and abs(records[0]['score']-.73105858)<1e-6
    assert records[0]['id'] is None
    p = torch.zeros(3,6,2)
    p[2,:,1] = 2.
    assert plan(dict(ego_fut_preds=p,ego_fut_cmd=torch.tensor([0.,0.,1.]))) == [
        [0.,float(2*i)] for i in range(1,7)]


def infer(model, arm, expected, info, mode):
    import time
    cpu = mode != 'gpu'
    setup(cpu=cpu)
    frames, zero, rear = replay()
    assert arm in ARMS
    tracks = []
    def capture(head, inp, outputs):
        tracks.append(decode(head, inp, outputs))
    if cpu:
        import cpu_stream
        runtime = cpu_stream.install(model)
    else:
        runtime = dict(device='cuda')
        model = model.to('cuda:0').eval()
    if mode=='cpu-probe':
        assert arm == 'actual'
        expected = [expected[i//5] for i in [45,60,75,95]]
    hook = model.pts_bbox_head.register_forward_hook(capture)
    rows = []
    try:
        for receipt in expected:
            start = time.perf_counter()
            f = frames[receipt['raw']//5]
            if mode=='cpu-probe':
                model.prev_frame_info.update(prev_bev=None,prev_pos=0,prev_angle=0,scene_token=None)
            data, actual = prepare(f,arm,zero,rear)
            assert actual == receipt
            tracks.clear()
            result = model(return_loss=False,rescale=True,**data)[0]['pts_bbox']
            assert len(tracks)==1 and model.prev_frame_info['prev_bev'] is not None
            rows.append(dict(raw=f['raw'], timestamp_us=f['timestamp_us'],speed=f['speed'],
                             bgr=actual['bgr'], bgr_sha256=actual['bgr'],
                             tracks=tracks[0], plan=plan(result), elapsed_s=time.perf_counter()-start,
                             peak_rss_kib=resource.getrusage(0).ru_maxrss,
                             reserved_MiB=None if cpu else torch.cuda.max_memory_reserved()/2**20))
            if cpu:
                write_json(D/'out'/(mode+'_'+arm+'.partial.json'),dict(
                    complete=False, model=info['model'], runtime=runtime, steps=rows))
            print('VAD', arm, f['raw'], len(tracks[0]))
            del data, result
    finally:
        hook.remove()
    assert len(rows)==(4 if mode=='cpu-probe' else 16 if arm=='nine' else 20)
    result = dict(model=info, arm=arm, runtime=runtime, complete=True,
                  stage='independent_frames' if mode=='cpu-probe' else 'fixed_pose_replay',
                  has_native_ids=False,
                  steps=rows, axes='right_forward_m', dt_s=.5,
                  box_order=['x','y','z_bottom','w','l','h','yaw','vx','vy'], 
                  decoder='CustomNMSFreeCoder', score_threshold=None, input_sha256=sha(D/'input_check.json'))
    write_json(D/'out'/((mode+'_' if cpu else '')+arm+'.json'),result)


def main():
    mode = sys.argv[1]
    assert mode in ('cpu','cpu-replay','cpu-probe','gpu')
    if mode == 'gpu':
        assert sys.argv[2] in ARMS and torch.cuda.is_available()
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    receipt = json.loads((D/'input_check.json').read_text())
    assert receipt['ok'] and receipt['signature']==signature()
    torch.manual_seed(0)
    model, info = build()
    if mode=='cpu':
        test_decoder(model)
        record = dict(ok=True, model=info, synthetic_decoder_check=True, 
                      input_sha256=sha(D/'input_check.json'), counts=receipt['counts'], 
                      forward_count=0, peak_rss_kib=resource.getrusage(0).ru_maxrss)
        write_json(D/'cpu_check.json',record)
        print(record)
    else:
        check = json.loads((D/'cpu_check.json').read_text())
        assert check['ok'] and check['model']==info
        assert check['input_sha256']==sha(D/'input_check.json')
        with torch.no_grad():
            infer(model,sys.argv[2],receipt['steps'][sys.argv[2]],info,mode)


if __name__ == '__main__':
    main()
