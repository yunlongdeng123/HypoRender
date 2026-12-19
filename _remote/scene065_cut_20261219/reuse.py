"""Determine when an earlier three-view offline ReCam frame could enter this rollout."""
from world import *
from collections import Counter
import sys

L=ROOT/'work'/'diff115'/'L1'
KEEP=JOB/'S1_front3_recam199_20261211'/'recam'
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'

def native(d,cam):
    anchor=read(d/'sensor.json')
    r=anchor
    seen=set()
    while r.get('reused_from'):
        d=Path(r['reused_from'])
        assert d not in seen and ROOT in d.parents
        seen.add(d)
        fp=d/'sensor.json'
        assert h(fp.read_bytes())==r['parent_sha256']
        r=read(fp)
        for k in ['checkpoint','actors','raw','timestamp_us']:
            assert anchor[k]==r[k]
        for k in ['K','T_map_camera','exposure_s','native_sha256']:
            assert anchor['views'][cam][k]==r['views'][cam][k]
    file=d/'native'/(cam+'.png')
    assert h(file.read_bytes())==anchor['views'][cam]['native_sha256']
    assert r['checkpoint']==MODEL
    return file

def audit():
    sc=Scene()
    seq=read(L/'rollout.json')['states']
    times=[r['raw'] for r in seq if 'plan' in r]
    records={}
    for cam in ['front_left','front','front_right']:
        name='CAM_'+cam.upper()
        p=KEEP/'merged'/'keep'/name/'complete.json'
        manifest=read(p)
        assert manifest['status']=='RECAM_199_COMPLETE' and manifest['checkpoint_sha256']==MODEL
        assert [r['raw'] for r in manifest['rows']]==list(range(199))
        assert all(r['camera']==name and r['stage']=='recam' and r['donor_raw']==r['raw'] for r in manifest['rows'])
        records[cam]=dict(manifest=h(p.read_bytes()),registered=199,decisions=[])
        for i in times:
            d=L/f'raw{i:03}'
            meta=read(d/'sensor.json')
            cond=native(d,cam)
            view=meta['views'][cam]
            r=manifest['rows'][i]
            delta=math.dist(sc.log[i]['ego'][:2],meta['actors']['ego'][:2])
            no_pose_edit=('ego' not in meta['edited'])
            if no_pose_edit:assert delta<1e-6
            # Even at a matching camera pose, the old output depends on the entire
            # bidirectional window (including later frames). Never feed that to a policy.
            flags=[]
            if r['donor_window'][1]>i:flags.append('future_context')
            if not no_pose_edit:flags.append('camera_moved')
            if 'a17' in meta['edited'] and view['owner_px']['a17']:flags.append('a17_visible_edit')
            if (r['width'],r['height'])!=(480,320):flags.append('different_raster')
            assert 'future_context' in flags
            records[cam]['decisions'].append(dict(raw=i,ego_delta_xy_m=round(delta,6),window=r['donor_window'],
                    excluded=flags,native=h(cond.read_bytes()),pixels_a17=view['owner_px']['a17']))
    return dict(rollout=h((L/'rollout.json').read_bytes()),checked_decision_views=len(times)*3,
                eligible_online=0,counts=dict(Counter(k for v in records.values() for d in v['decisions'] for k in d['excluded'])),
                baseline=records)
if __name__=='__main__':write(ROOT/'baseline_check.json',audit())
