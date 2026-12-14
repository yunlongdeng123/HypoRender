"""Use the same clip encoder, adding only verified optional compositing trials."""
from pathlib import Path
import argparse
import json
import hashlib
import media

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('dest',type=Path)
    args=cli.parse_args()
    root=args.root.resolve(strict=True)
    for case in ('a9_speed','a7_delete'):
        target=root/'outputs'/case/'protected/front'
        source=root/'preserve'/case/'199'
        if not (source/'complete.json').is_file():continue
        meta=json.loads((source/'complete.json').read_bytes())
        assert meta['checkpoint']==media.SHA and meta['method']=='protected' and meta['case']==case
        assert meta['camera']=='front' and [r['raw'] for r in meta['rows']]==list(range(199))
        assert all(sha(Path(row['path']))==row['sha256'] for row in meta['rows'])
        assert (source/'audit.json').is_file()
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source,target_is_directory=True)
        assert target.resolve(strict=True)==source.resolve(strict=True)
    media.OUTPUTS=media.OUTPUTS+('protected',)
    if (root/'metrics/pickup_verified.json').is_file():
        source=root/'pickup_soft'
        audit=json.loads((root/'metrics/pickup_verified.json').read_bytes())
        meta=json.loads((source/'complete.json').read_bytes())
        assert sha(source/'complete.json')==audit['sha256']
        assert meta['prior']==sha(root/'preserve/a9_speed/199/complete.json')
        assert meta['checkpoint']==media.SHA and meta['code']==sha(Path(__file__).with_name('pickup_soft.py'))
        assert not meta['probe'] and all(not audit[k] for k in ('current_a9_changed','other_dynamic_actors_changed'))
        target=root/'outputs/a9_speed/pickup_soft/front'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source,target_is_directory=True)
        assert target.resolve(strict=True)==source.resolve(strict=True)
        media.OUTPUTS=media.OUTPUTS+('pickup_soft',)
    source=root/'preserve/a7_delete/199/a7_edge_v3'
    if (source/'complete.json').is_file():
        meta=json.loads((source/'complete.json').read_bytes())
        assert meta['source']['protected']==sha(source.parent/'complete.json')
        assert meta['source']['recam']==sha(root/'outputs/a7_delete/recam/front/complete.json')
        assert meta['audit_sha256']==sha(source/'audit.json')
        assert meta['code_sha256']==sha(Path(__file__).with_name('a7_edge.py'))
        assert meta['case']=='a7_delete' and not meta['probe'] and meta['frames']==199
        assert meta['summary']['unexpected_changes']==0
        assert meta['summary']['a2']['before']['bright']>meta['summary']['a2']['after']['bright']
        target=root/'outputs/a7_delete/a7_edge/front'
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_symlink() and target.resolve()==(source.parent/'a7_edge').resolve():
            old=target.with_name('front_v2')
            assert not old.is_symlink() and not old.exists()
            target.rename(old)
        if not target.exists():target.symlink_to(source,target_is_directory=True)
        assert target.resolve(strict=True)==source.resolve(strict=True)
        media.OUTPUTS=media.OUTPUTS+('a7_edge',)
    for case in media.CASES:
        source=root/'handoff'/case
        if not (source/'complete.json').is_file():continue
        result=root/'outputs'/case/'recam/front/complete.json'
        manifest=json.loads((source/'complete.json').read_bytes())
        original=json.loads(result.read_bytes())
        assert sha(result)==manifest['source']
        assert manifest['checkpoint']==media.SHA and manifest['method']=='aligned'
        assert manifest['code']==sha(Path(__file__).with_name('handoff.py'))
        assert manifest['pins']['code']==sha(Path(__file__).with_name('seam_check.py'))
        assert len(manifest['changes'])==8 and len(manifest['rows'])==199
        assert [i for i,(x,y) in enumerate(zip(original['rows'],manifest['rows'])) if x!=y]==manifest['changes']
        peaks=manifest['peaks']
        if not (peaks['aligned']['cut_mae']<peaks['hard']['cut_mae'] and
                peaks['aligned']['edge_loss']<peaks['soft8']['edge_loss'] and
                peaks['aligned']['excess']<peaks['hard']['excess']):
            print("Retaining diagnostic only",case)
            continue
        target=root/'outputs'/case/'aligned/front'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source,target_is_directory=True)
        assert target.resolve(strict=True)==source.resolve(strict=True)
    media.OUTPUTS=media.OUTPUTS+('aligned',)
    source=root/'right_local'
    if (source/'complete.json').is_file():
        meta=json.loads((source/'complete.json').read_bytes())
        assert meta['code_sha256']==sha(Path(__file__).with_name('right_local.py'))
        assert meta['inputs']['candidate']==sha(root/'right_candidate/complete.json')
        assert meta['summary']['stable_changed']==meta['summary']['exterior_changed']==0
        assert meta['summary']['edge_after']<meta['summary']['edge_before']
        assert meta['case']=='a7_delete' and meta['frames']==199
        for method,src in [('candidate',root/'right_candidate'),('right_local',source)]:
            target=root/'outputs/a7_delete'/method/'front_right'
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.symlink_to(src,target_is_directory=True)
            assert target.resolve(strict=True)==src.resolve(strict=True)
        media.OUTPUTS=media.OUTPUTS+('right_local',)
    print(json.dumps(media.publish(root,args.dest)))

if __name__=='__main__':main()
