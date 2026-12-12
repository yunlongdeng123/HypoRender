"""Freeze and recheck the actual raw070 dependencies without CUDA or model loads."""
import sys
from pathlib import Path
import argparse
import subprocess

import gpu_backend as gb
import gpu_sequence as seq
from scene import A, J, S, R, SHA, CAMS, ROOT, NAMES, CATALOG, P0, World, read, sha, save, inputs
from gpu_queue import S1, RECAM, env

def check(ok, name):
    if not ok:
        raise ValueError(str(name))

def build():
    check(__debug__, 'Do not disable assertions')
    plan=seq.load_inputs()
    check(plan['source']==inputs(), 'Changed source state')
    state=World(plan['source'])
    counts={}
    for mode in seq.MODES:
        keys, cameras=seq.schedule(plan,mode)
        counts[mode]=len(keys)*len(cameras)
    check(counts==dict(probe=24,engineering=121,formal=768),counts)
    for r in plan['records']:
        state.compile(**r['request'])
    registry=read(ROOT/'registry_check.json')
    check(registry['checked']==29 and registry['catalog_sha']==CATALOG['sha256']
          and registry['passed'] and set(NAMES)==set(registry['visible_assets']), 'catalog')
    check(set(gb.EDITABLE)==set(NAMES[a] for a in P0), 'asset binding')
    check((R/'queue/gpu.lock').is_file(), 'shared GPU lease')
    files={}
    def pin(p,expect=None):
        path=Path(p)
        key=str(path.relative_to(J))
        if key not in files: files[key]=sha(path)
        if expect is not None: check(files[key]==expect,key)
        return files[key]
    for p in sorted(ROOT.glob('*.py')):
        compile(p.read_bytes(),str(p),'exec')
        pin(p)
    for name in ('candidates','registry','registry_check','plan','inputs','geometry','preparation',
                 'appearance_test','gpu_check','bridge_check','live_check'):
        pin(ROOT/(name+'.json'))
    pin(ROOT/'road.npz',seq.ROAD)
    for p in ('wosac/inputs/local065.json','visual/extension/adapt/trajectory.npy','visual/extension/adapt/result.json',
              'cpuanchor/audit.json','cpuanchor/shadows.py','visual/libsplat.so','visual/splat.py','cpuanchor/receiver.so'):
        pin(A/p)
    for n,h in read(A/'cpuanchor/audit.json')['files'].items(): pin(A/'cpuanchor'/n,h)
    for name in ('libsplat_metric.so','splat_metric.cpp'):pin(ROOT/name)
    pin(A/'cpuanchor/env.npy')
    ckpt,config,rows=gb.metadata()
    pin(ckpt,SHA)
    pin(Path(config['front3_views']),config['front3_views_sha256'])
    for n,h in gb.PINS.items(): pin(S/n,h)
    index=seq.cpu_index()
    check(len(index)==93,'CPU comparisons')
    for cam in CAMS:
        pin(ROOT/'cpu'/cam/'done.json')
        for key in seq.PROBE:
            if key!='base_restore':
                pin(ROOT/'cpu'/cam/(key+'.npz'),index[cam,key])
        p=R/'recam/merged/keep'/('CAM_'+cam.upper())/'complete.json'
        pin(p)
        prior=read(p)
        check(prior['checkpoint_sha256']==SHA and prior['all_frames_true_native_model_output']
              and prior['route']=='keep' and prior['physical_offset_m']==0,cam)
        row=prior['rows'][70]
        check(row['camera']=='CAM_'+cam.upper() and row['raw']==70,cam)
        pin(row['frame_path'],row['frame_sha256'])
    source=R/'diagnostics/temporal_auto_20261212/selected/070'
    pin(source/'provenance.json')
    qwen=read(source/'provenance.json')
    check(qwen['kind']=='canonical' and qwen['checkpoint_sha256']==SHA,'canonical donor')
    pin(source/'delete_a9.png',qwen['sha256'])
    folder=ROOT/'selected3'
    selected=read(folder/'snapshots.json')
    clips=read(folder/'motion.json')
    stamp=pin(folder/'snapshots.json')
    pin(folder/'motion.json')
    from review import edit_sha
    check(selected['method_sha']==clips['method_sha']==edit_sha() and selected['checkpoint']==SHA
          and selected['plan_sha']==seq.PLAN and selected['road_sha']==seq.ROAD,'review identity')
    check(len(selected['files'])==372 and len(clips['files'])==3,'review coverage')
    for meta in (selected,clips):
        for f,e in meta['files'].items(): check(sha(folder/f)==e['sha'],f)
    live=read(ROOT/'live_check.json')
    check(live['passed'] and live['review_sha256']==stamp and live['live_calls']==10
          and len(live['negative_requests'])==15 and live['native_rgb_depth_alpha_shadow_exact'],'live calls')
    for f,h in live['sources'].items():pin(ROOT/f,h)
    geo=read(ROOT/'geometry.json')
    check(geo['integrity_passed'] and geo['camera_queries']==93 and geo['plan_sha256']==seq.PLAN,'geometry')
    prep=read(ROOT/'preparation.json')
    check(prep['source']==stamp and prep['frames']==93 and prep['max_tensor_error']==0,'vendor preprocessing')
    pin(ROOT/'recam_bridge.py',prep['vendor']['bridge'])
    for f,h in prep['vendor']['helpers'].items():pin(R/'recam'/f,h)
    for f,h in prep['vendor']['vendor'].items():
        pin(J/'NovelView_video_priors_20261209/vendor/ReCamDriving/src/recamdriving'/f,h)
    for asset in ('model','vae','ffmpeg'):
        pin(prep['model'][asset],prep['model'][asset+'_sha256'])
    for exe in (S1,RECAM):
        check(exe.is_file(),exe)
        subprocess.run([exe,'-B',str(ROOT/('gpu_queue.py' if exe==S1 else 'recam_bridge.py')),'self-test'],
                       env=env(exe),cwd=ROOT,check=True,stdout=subprocess.PIPE)
    return dict(schema=1,scene=CATALOG['scene_key'],catalog_sha=CATALOG['sha256'],checkpoint=SHA,
                anchor_raw=70,plan_sha=seq.PLAN,keys=257,collision_only=['a9_5'],cameras=list(CAMS),
                cpu_previews=93,native_preprocessing=93,probe_replay_required=True,
                scheduled_camera_queries=counts,recam_windows=6,window_frames=121,minimum_cuda_seconds=600,
                files=files)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    what=parser.add_mutually_exclusive_group(required=True)
    what.add_argument('--freeze',action='store_true')
    what.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    result=build()
    target=ROOT/'release.json'
    if args.freeze and not target.exists():save(target,result)
    check(read(target)==result,'Different release or upstream files')
    print('verified',sha(target),len(result['files']),'pins',result['scheduled_camera_queries'])
