"""Persist the two geometric candidates on the server. Dispose of this screening run's private transport cache only."""
from pathlib import Path
import json,os,shutil,subprocess
from read_scene import digest
from candidate import CLOUD,BASE
def check_mount():
    assert subprocess.check_output(['findmnt','-rn','-T',str(CLOUD),'-o','TARGET,FSTYPE'],text=True).strip()=='/cloud/cloud-s3fs fuse.s3fs'
def main():
    rows=[]
    here=Path(__file__).resolve().parent
    assert here==Path('/root/autodl-tmp/_wsjob/ego_ped_search_20261220')==Path.cwd()
    check_mount()
    for c in json.loads(Path('qa/candidates.json').read_text())['candidates']:
        num=int(c['scene'][-3:]);folder=here/f't{num:03d}'
        x=json.loads((folder/'tracks.json').read_bytes())
        assert x['context']==c['context']
        ctx=x['context']
        name=f'segment-{ctx}_with_camera_labels.tfrecord'
        dest=CLOUD/name
        source=here/(ctx+'.partial')
        assert source.parent==here and source.resolve()==source
        hits=json.loads((folder/'hits.json').read_bytes())
        retained=num in (766,692,198)
        if source.exists():
            assert source.is_file() and source.stat().st_nlink==1 and digest(source)==x['sha256']
            if retained and not dest.exists():
                check_mount()
                with source.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g,4<<20)
        if retained:
            check_mount()
            assert dest.is_file() and digest(dest)==x['sha256']
        if source.exists():source.unlink()
        rows.append(dict(number=num,context=ctx,frames=len(x['frames']),sha256=x['sha256'],public_source=BASE+name,
            first_pedestrian_hits=len(hits),people=len({a['actor'] for a in hits}),
            cloud=str(dest) if retained else None))
        print(num,len(hits),retained,flush=True)
    assert len(rows)==12
    Path('screened.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
