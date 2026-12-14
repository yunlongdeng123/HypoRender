"""Publish a minimal media whitelist as actual formal windows finish. CPU only."""
from __future__ import annotations

import argparse
import datetime
import fcntl
from pathlib import Path
import time

from PIL import Image

from common import CAMERAS, ROOT, WINDOWS, now, read, sha, write
from run_window import rgb_sha, verify_result

CAMERA_KEYS={'CAM_FRONT_LEFT':'front_left','CAM_FRONT':'front','CAM_FRONT_RIGHT':'front_right'}


def preview(path,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        temp=dest.with_suffix('.partial.webp')
        with Image.open(path) as source:
            source.convert('RGB').save(temp,format='WEBP',quality=90,method=4)
        temp.replace(dest)
    with Image.open(dest) as image:
        assert image.size==(832,480)
        digest=rgb_sha(image.convert('RGB'))
    return dict(sha256=sha(dest),decoded_rgb_sha256=digest,bytes=dest.stat().st_size,width=832,height=480)


def publish_inputs(state):
    manifest_path=ROOT/'prepared/keep/manifest.json'
    if not manifest_path.exists():return
    if state.get('input_manifest_sha256')==sha(manifest_path):return
    manifest=read(manifest_path)
    records=[]
    for row in manifest['rows']:
        camera=CAMERA_KEYS[row['camera']]
        for role,stage in (('source','actual'),('condition','native_recam_crop')):
            item=row[role]
            assert sha(item['path'])==item['sha256']
            file=f"media/{stage}/{camera}/raw{row['raw']:03}.webp"
            data=preview(item['path'],ROOT/'release'/file)
            records.append(dict(raw=row['raw'],camera=camera,stage=stage,file=file,**data,
                source_frame_sha256=item['sha256'],source_rgb_sha256=item['rgb_sha256'],
                donor_raw=row['raw'],physical_offset_m=0,
                provenance=('same-camera real rectified reference RGB' if role=='source' else 'selected S1 35K original-camera RGB')+
                 '; native public ReCam resize 480x320->832x555, center crop x0/y38 to832x480',
                original_frame_path=row['reference_original_path'] if role=='source' else row['native_strip_path'],
                original_frame_sha256=row['reference_original_sha256'] if role=='source' else row['native_strip_sha256']))
    state['input_rows']=records
    state['input_manifest_sha256']=sha(manifest_path)


def publish_windows(state):
    windows=state.setdefault('windows',{})
    for route,cameras in (('keep',CAMERAS),('delete_a9_qwen',('CAM_FRONT',))):
        for camera in cameras:
            for start,end in WINDOWS:
                key=f'{route}/{camera}/w{start:03}_{end:03}'
                receipt=ROOT/'runs'/route/camera/f'w{start:03}_{end:03}_steps50'/'complete.json'
                if not receipt.exists():continue
                digest=sha(receipt)
                if key in windows:
                    assert windows[key]['receipt_sha256']==digest
                    continue
                result=verify_result(receipt.parent)
                assert result['identity']['steps']==50 and result['identity']['offset_m']==0
                assert result['identity']['raw_start']==start and result['identity']['raw_end']==end
                camera_key=CAMERA_KEYS[camera]
                stage='recam' if route=='keep' else 'delete_recam'
                rows=[]
                for row in result['frames']:
                    file=f"media/{stage}/{camera_key}/w{start:03}_{end:03}/raw{row['raw']:03}.webp"
                    data=preview(row['path'],ROOT/'release'/file)
                    rows.append(dict(raw=row['raw'],camera=camera_key,stage=stage,file=file,**data,
                        donor_raw=row['raw'],donor_window=[start,end],donor_index=row['index'],
                        source_frame_sha256=row['sha256'],source_rgb_sha256=row['rgb_sha256'],
                        window_receipt_sha256=digest,steps=50,seed=0,physical_offset_m=0,
                        provenance='actual released ReCamDriving output; same-camera 0m; seed0/50steps; no input copying'))
                video=result['video']
                original=Path(video['path'])
                file=f'media/{stage}/{camera_key}/w{start:03}_{end:03}_121_10hz.mp4'
                dest=ROOT/'release'/file
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():__import__('os').link(original,dest)
                assert sha(dest)==video['sha256']
                windows[key]=dict(rows=rows,receipt_sha256=digest,
                    artifact=dict(file=file,sha256=video['sha256'],bytes=dest.stat().st_size,
                                  kind='video',frames=121,fps=10,camera=camera_key,stage=stage,donor_window=[start,end]))


def snapshot(state):
    rows=list(state.get('input_rows',[]))
    artifacts=[]
    complete=[]
    windows=state.get('windows',{})
    for route,cameras in (('keep',CAMERAS),('delete_a9_qwen',('CAM_FRONT',))):
        for camera in cameras:
            first=windows.get(f'{route}/{camera}/w000_120')
            second=windows.get(f'{route}/{camera}/w078_198')
            if first:
                # Until the second window is finished the first is a visible provisional donor.
                rows.extend(r for r in first['rows'] if not second or r['raw']<=98)
                artifacts.append(first['artifact'])
            if second:
                rows.extend(r for r in second['rows'] if not first or r['raw']>=99)
                artifacts.append(second['artifact'])
            merged=ROOT/'merged'/route/camera/'complete.json'
            if merged.exists():
                proof=read(merged)
                video=proof['video']
                path=Path(video['path'])
                assert sha(path)==video['sha256']
                file=str(path.relative_to(ROOT/'release'))
                artifacts.append(dict(file=file,sha256=video['sha256'],bytes=path.stat().st_size,
                    kind='video',frames=199,fps=10,camera=CAMERA_KEYS[camera],
                    stage='recam' if route=='keep' else 'delete_recam',merge='hard cut raw98/99'))
                complete.append(dict(route=route,camera=CAMERA_KEYS[camera],
                    receipt_sha256=sha(merged),overlap_metrics=read(proof['overlap_metrics']['path'])))
    unique={(r['raw'],r['camera'],r['stage']):r for r in rows}
    assert len(unique)==len(rows)
    return dict(schema=1,updated_at_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        rows=rows,artifacts=artifacts,complete_routes=complete,
        merge_policy='first window0..120 / second78..198; fixed donor0..98 then99..198; no blending',
        geometry='same-camera identity source/target; 0m physical displacement; public resize and crop',
        checkpoint_sha256='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33',
        quality_verdict='pending',human_verdict=None)


def main(watch=False):
    lock_path=ROOT/'release/publisher.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_path.open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=ROOT/'release/publisher_state.json'
    state=read(path) if path.exists() else {}
    while True:
        try:
            publish_inputs(state)
            publish_windows(state)
            payload=snapshot(state)
            write(path,state)
            write(ROOT/'release/index.json',payload)
            write(ROOT/'release/publisher_status.json',dict(status='UP_TO_DATE',time=now(),
                  rows=len(payload['rows']),artifacts=len(payload['artifacts']),complete=len(payload['complete_routes'])))
            if not watch or len(payload['complete_routes'])==4:break
        except Exception as exc:
            write(ROOT/'release/publisher_status.json',dict(status='FAILED_RETRYABLE',time=now(),error=repr(exc)))
            if not watch:raise
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true')
    main(p.parse_args().watch)
