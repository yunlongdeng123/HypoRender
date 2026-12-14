"""Bind candidate-page aliases to the frozen physical and appearance tables by track ID."""
import json, gzip, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
J=Path('/root/autodl-tmp/_wsjob')
def get(p):
    return json.loads(p.read_bytes())

def bind():
    d=get(ROOT/'candidates.json')
    source=J/'hugsim_alignment_20261206/data'
    file=source/'physics/map_tracks.json.gz'
    assert d['context_id']=='15021599536622641101_556_150_576_150' and d['scene_key']=='waymo-val-065'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a'
    table=json.loads(gzip.decompress(file.read_bytes()))
    a=J/'streetworld_iteration_20261212'
    audit=get(a/'cpuanchor/audit.json')
    orig=get(source/'actor_mapping.json')
    tracks={i['id']:i for i in get(a/'wosac/inputs/local065.json')['tracks']}
    active=set(audit['cameras']['0']['active_tags'])-{0}
    for c in audit['cameras'].values(): assert set(c['active_tags'])==active|{0}
    frame=table['frames'][70]
    boxes={r['track_id']:r for r in frame['boxes']}
    rows={}
    for name,tid in d['aliases'].items():
        tag=orig['track_to_owner'].get(tid)
        if tag is not None:assert orig['owner_to_track'][str(tag)]==tid
        idx=table['track_indices'].get(tid)
        oid=idx+1 if idx is not None else None
        boxed=tid in boxes
        if boxed:
            box=boxes[tid]
            assert box['track_index']==idx and oid in tracks
            pose=tracks[oid]['states'][-1][:4]
            centre=np.asarray(box['xyz'])+frame['map_offset']
            assert np.max(abs(centre-pose[:3]))<.001 and abs(box['yaw']-pose[3])<1e-5
        rows[name]=dict(tag=tag,object_id=oid,in_world=boxed,renderable=bool(tag in active))
        if tag in active:assert boxed
    assert {d['tag'] for d in rows.values() if d['renderable']}==active
    assert rows['a0']['in_world'] and not rows['a0']['renderable']
    assert len({v['object_id'] for v in rows.values() if v['in_world']})==sum(v['in_world'] for v in rows.values())
    out=dict(catalog_sha=d['sha256'],aliases=rows)
    p=ROOT/'registry.json'
    content=(json.dumps(out,indent=2)+'\n').encode()
    if p.is_file():assert p.read_bytes()==content
    else:p.write_bytes(content)
    status=dict(passed=True,scene=d['scene_key'],catalog_sha=d['sha256'],source=d['source'],checked=len(rows),
                visible_assets=[n for n,r in rows.items() if r['renderable']],
                physics_only=[n for n,r in rows.items() if not r['renderable'] and r['in_world']])
    (ROOT/'registry_check.json').write_text(json.dumps(status,indent=2)+'\n')
    print(status)

if __name__=='__main__':bind()
