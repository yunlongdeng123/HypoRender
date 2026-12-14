"""Validate the delivered 199-frame clips and their donor windows on Windows."""

from datetime import datetime, timedelta, timezone
import subprocess

from common import CAMERAS, REPORT, SELECTED_SHA, checked_media_path, emit, read, sha256


def verify_delivery():
    manifest_path = REPORT / 'manifest.json'
    manifest = read(manifest_path)
    audit = read(REPORT / 'checks/qwen_35k_inputs_final.json')
    assert audit['status'] == 'PASSED' and audit['checkpoint_sha256'] == SELECTED_SHA
    assert audit['reproduced_current_inputs'] == audit['verified_model_calls'] == 398
    assert audit['audited_frames'] == audit['verified_composites'] == 199
    assert audit['native_front_playback_pixel_error'] == audit['old_prediction_reuse'] == 0
    assert audit['manual_anchor_bypass'] == 0
    requested = {('recam', camera) for camera in CAMERAS} | {('delete_recam', 'front')}
    routes = {(('recam' if row['route'] == 'keep' else 'delete_recam'), row['camera']): row
              for row in manifest['complete_routes']}
    assert set(routes) == requested
    durations = []
    for stage, camera in sorted(requested):
        rows = sorted((row for row in manifest['rows'] if row['stage'] == stage and row['camera'] == camera),
                      key=lambda row: row['raw'])
        assert [row['raw'] for row in rows] == list(range(199))
        overlap = routes[stage, camera]['overlap_metrics']
        assert [row['raw'] for row in overlap['rows']] == list(range(78, 121))
        assert overlap['seam']['cut_between_raw'] == [98, 99]
        for row in rows:
            assert row['steps'] == 50 and row['physical_offset_m'] == 0 and row['seed'] == 0
            window = [0, 120] if row['raw'] <= 98 else [78, 198]
            assert row['donor_window'] == window and row['donor_raw'] == row['raw']
            assert sha256(checked_media_path(row['file']).read_bytes()) == row['sha256']
        videos = [item for item in manifest['artifacts'] if item['stage'] == stage and item['camera'] == camera]
        assert len(videos) == 1 and videos[0]['frames'] == 199 and videos[0]['fps'] == 10
        video = videos[0]
        path = checked_media_path(video['file'])
        assert sha256(path.read_bytes()) == video['sha256']
        result = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:v:0',
                                          '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'framehash',
                                          '-hash', 'sha256', 'pipe:1'], text=True, timeout=120).splitlines()
        assert '#dimensions 0: 832x480' in result and '#tb 0: 1/10' in result
        frames = [line.split(',') for line in result if line and not line.startswith('#')]
        assert len(frames) == 199 and len({row[-1].strip() for row in frames}) == 199
        assert all([int(x) for x in row[:-1]] == [0, index, index, 1, 832*480*3] for index, row in enumerate(frames))
        durations.append(dict(stage=stage, camera=camera, frames=199, fps=10, video_sha256=video['sha256'],
                              seam=overlap['seam'], overlap_frames=len(overlap['rows']),
                              overlap_mean_mae=overlap['mean_overlap_mae']))

    receipt = dict(passed=True, checked_at_sgt=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                   manifest_sha256=sha256(manifest_path.read_bytes()), qwen_35k_verified_calls=398,
                   recam_formal_frames=796, decoded_clips=durations, training_updates=0, power_actions=0)
    emit(REPORT / 'checks/final_delivery_validation.json', receipt)
    return receipt


if __name__ == '__main__':
    print(verify_delivery(), flush=True)
