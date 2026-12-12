"""Synthetic CPU acceptance fixtures in a temporary directory. No model calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import cv2

import audit_run as a
import audit_metrics as m
from scene import NAMES, SHA, CAMS, save, sha, read


def camera():
    tags = np.zeros((320, 480), 'uint8')
    tags[142:187, 166:233] = NAMES['a9']
    mask = np.zeros_like(tags, bool)
    return dict(K=np.array([[300., 0, 240.], [0, 300., 160.], [0, 0, 1.]]),
                T_map_camera=np.eye(4), owner=tags, exposed_mask=mask, repair_mask=mask,
                prior_mask=mask, depth=np.full_like(tags, 10., dtype='f'),
                alpha=np.ones_like(tags, 'f'))


def test_motion():
    g = camera()
    xy = np.array([[199., 157.]])
    f = dict(g=g, poses={'a9':np.eye(4)})
    p = np.eye(4)
    p[0, 3] = .1
    uv, z, ok = m.backproject(dict(g=g, poses={'a9':p}), f, xy, np.array([10.]), 'a9')
    np.testing.assert_allclose(uv, xy-[3.,0.])
    assert ok.all() and z[0] == 10.
    shifted = dict(g=dict(g, T_map_camera=p), poses={'a9':p})
    np.testing.assert_allclose(m.backproject(shifted, f, xy, np.array([10.]), 'a9')[0], xy)
    np.testing.assert_allclose(m.backproject(shifted, f, xy, np.array([10.]))[0], xy+[3.,0.])
    # A light patch in a vacated road region returns to the old body colour.
    old = np.zeros((320,480,3), 'uint8')
    base = m.frame(g, {}, old, old, None, False)
    cur = m.frame(dict(g, depth=g['depth']+1.), {}, old+100, old, None, False)
    cur['masks']['road'][145:160,180:220] = True
    assert m.old_body(cur, base)['a9'] == dict(eligible=600, closer=600, rate=1.)
    h = np.eye(4)
    h[:3,:3] = [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]
    h[2,3] = 2.
    ground = dict(step=.04, height=np.zeros((400,600),'f'), origin=np.array([-12., 0.]))
    one = np.zeros_like(g['owner'], bool)
    one[220,240] = True
    assert m.road_mask(dict(g, T_map_camera=h), one, ground).sum() == 1
    assert not m.road_mask(dict(g, T_map_camera=h, depth=g['depth']+5), one, ground).any()


def ticket(run, stage, action, receipt):
    folder = run/'stages'/stage
    out = folder/'1/out'
    save(out/('pair.json' if action == 'prepare' else 'complete.json'), receipt)
    spec = dict(stage=dict(name=stage, action=action), binding_sha256=sha(run/'binding.json'),
                gate_sha256=sha(run/'smoke_gate.json'))
    entry = dict(attempt='1', spec=spec)
    save(folder/'active.json', entry)
    save(out.parent/'request.json', entry)
    save(folder/'accepted.json', dict(request_sha256=sha(folder/'active.json'), output=str(out),
         receipt_sha256=sha(out/('pair.json' if action == 'prepare' else 'complete.json')),
         metrics={'digest':SHA}))


def png(x):
    valid, data = cv2.imencode('.png', x)
    assert valid
    return data.tobytes(), a.seq.fingerprint(x[:,:,::-1])


def setup(run):
    keys = ['base', 'a9_1', 'a9_3', 'both_5', 'a20_2', 'delete_a9', 'delete_a3',
            'a3_forward', 'a3_lateral', 'a3_yaw', 'a3_joint', 'ego_yaw', 'ego_side', 'ego_a9']
    keys += a.queue.steps('E4') + a.queue.steps('E5')
    state = dict(pose=np.eye(4).tolist(), dims=[1,1,1])
    source = dict(checkpoint=SHA, anchor_raw=70, roster=dict.fromkeys(['ego', *NAMES], state))
    rows = [dict(key=k, request=dict(timestamp=int(k[3:])/10 if k.startswith('E') else 0.),
                 gap_m=3., contacts=[]) for k in keys+['a9_5']]
    frozen = {n:sha(a.ROOT/n) for n in ('scene.py', 'gpu_queue.py', 'gpu_sequence.py', 'appearance.py',
                                       'road_patch.py', 'registry.json')}
    frozen['plan.json'] = a.seq.PLAN
    save(run/'binding.json', dict(folder=str(run), checkpoint=SHA, hardware={}, frozen=frozen))
    save(run/'smoke_gate.json', dict(binding_sha256=sha(run/'binding.json'),
                                     requirements={'paired_cuda_seconds':601}))
    g = camera()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **g)
    view = dict(stats={'outside_support_changes':0}, hashes={k:a.seq.fingerprint(v) for k,v in g.items()},
                visibility={k:dict(active=True, pixels=int((g['owner']==t).sum())) for k,t in NAMES.items()})
    src = run/'stages/s1_formal/1/out'
    pair = run/'stages/E4_front_pair/1/out'
    movie = run/'stages/E4_front/1/out'
    (pair/'frames').mkdir(parents=True)
    (movie/'frames').mkdir(parents=True)
    receipts, prepared, frames = {}, [], []
    base = np.full((480,832,3), 108, 'uint8')
    base[212:277,291:398] = np.random.default_rng(1).integers(50,170,size=(65,107,3),dtype='uint8')
    fixture = {n:png(base+n) for n in [0, 1, 2, 48]}
    native = cv2.resize(base, (480,320))
    for i, key in enumerate(a.queue.steps('E4')):
        folder = src/key
        folder.mkdir(parents=True)
        mask = folder/'front_geometry.npz'
        mask.write_bytes(buffer.getvalue())
        original = folder/'front_candidate.png'
        original.write_bytes(png(native+int(i==58))[0])
        save(folder/'receipt.json', dict(key=key, checkpoint=SHA, request=dict(timestamp=i/10),
             timestamp=i/10, views={'front':view}, files={mask.name:sha(mask), original.name:sha(original)}))
        receipts[key] = sha(folder/'receipt.json')
        before, after = pair/'frames'/(key+'.png'), movie/'frames'/(key+'.png')
        f, t = fixture[int(i==58)], fixture[48 if i==53 else 2]
        before.write_bytes(f[0])
        after.write_bytes(t[0])
        ref = dict(path=str(before), sha256=sha(before), rgb_sha256=f[1])
        prepared.append(dict(step=i, key=key, timestamp_s=i/10, camera='front', input_path=str(original),
                        input_sha256=sha(original), receipt_sha256=receipts[key], source=ref, condition=ref))
        frames.append(dict(index=i, step=i, key=key, timestamp_s=i/10, path=str(after),
                           sha256=sha(after), rgb_sha256=t[1]))
    ticket(run, 's1_formal', 'formal_s1', dict(mode='formal', checkpoint=SHA, digest=SHA,
           cameras=CAMS, keys=keys, states=256, receipts=receipts, plan_sha256=a.seq.PLAN,
           owner_codes=dict(NAMES, static=0, background=255), road_sha256=a.seq.ROAD))
    identity = dict(route=a.queue.ROUTE, case='E4', camera='front', checkpoint_sha256=SHA, anchor_raw=70)
    ticket(run, 'E4_front_pair', 'prepare', dict(identity, input_folder=str(src), rows=prepared,
           fps=10, frame_count=121, verified_native_preprocessing=121, source_condition_pose_equal=True,
           lateral_offset_m=0))
    identity.update(steps=50, seed=0, pair_sha256=sha(pair/'pair.json'), dependencies={})
    ticket(run, 'E4_front', 'formal', dict(identity=identity, phase='formal', hardware={}, frames=frames,
           status='DYNAMIC_RECAM_WINDOW_COMPLETE', finite_model_outputs=50, calls=[dict(cuda_seconds=1.)]*50,
           pair_path=str(pair/'pair.json'), peak_reserved_bytes=1, optimizer_updates=0,
           real_cuda_sampling_seconds=50., cold_restore_from=None))
    return dict(source=source, records=rows)


def main():
    cv2.setNumThreads(1)
    test_motion()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = setup(root)
        with patch.object(a, 'load_road', return_value=None), patch.object(a.seq, 'load_inputs', return_value=plan):
            audit = a.Run(root)
        target = root/'metrics'
        with contextlib.redirect_stdout(io.StringIO()):
            info = a.process(audit, target, 'E4_front')
            a.index(audit, target)
        assert a.current(audit, target, 'E4_front')
        summary = read(target/'summary.json')
        assert summary['recam_frames'] == 121 and not summary['complete']
        stats = info['windows']['E4_front']
        assert stats['changed_input_repeat_output'] == ['E4_058', 'E4_059']
        assert any(v['key']=='E4_053' and v['signal']=='temporal_excess' for v in stats['events'])
        assert stats['regions']['a9']['tracked_pairs'] > 100
        assert 'E4_053' in summary['picks']
        (root/'stages/E4_front/1/out/complete.json').write_bytes(b'{}')
        try:
            a.accepted(root, 'E4_front')
        except ValueError:
            pass
        else:
            raise AssertionError('Changed receipt accepted')
    print(json.dumps(dict(synthetic=True, gpu_calls=0, motion=True, road=True,
         accepted_frames=121, jump='E4_053', frozen=['E4_058','E4_059'], changed_receipt_rejected=True)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main()
