"""Archive this attempt in its own hash-qualified location, retaining both formal checkpoints on SSD."""
from archive import A, J, read, sha, save, disk, archive, put, boot
from pathlib import Path
import sys,re,shutil
def run(attempt):
    assert re.fullmatch('[a-zA-Z0-9_-]+',attempt)
    folder=J/'coord/trials'/attempt/'job'
    main=folder/'formal_SH/complete_005000.pt'
    h=read(main.with_suffix('.pt.json'))['sha256']
    assert h==read(J/'coord/eval/Z05/manifest.json')['checkpoint']
    files={}
    paths=sorted(q for q in folder.rglob('*.pt') if q.with_suffix('.pt.json').is_file() and q.name.startswith(('complete_','restore_probe','step_')))
    assert main in paths and folder/'formal_R/complete_002000.pt' in paths
    for q in paths:
        files[str(q.relative_to(J))]=archive(q,False)
        print('archived',q,flush=True)
    out=disk()/'meta'/h
    meta=[*sorted((A/'init').glob('*.py')),*sorted((A/'coord').rglob('*.py')),A/'coord/preflight.json',J/'coord/trials/ready.json',
        J/'coord/D/build.json',J/'coord/scene/offsets.json',J/'coord/eval/Z05/manifest.json',
        *sorted(folder.glob('*.json')),*[q for q in sorted(folder.glob('*/*')) if q.is_file() and q.name in (
        'steps.jsonl','finished.json','effective_protocol.json','restore.json','transform.json','init_applied.json','confidence_receipt.json','manifest.json')]]
    for q in meta:
        name=str(q.relative_to(J) if q.is_relative_to(J) else q.relative_to(A.parent))
        files[name]=put(q,out/name)
    save(folder.parent/'archive.json',dict(boot=boot(),files=files,sha256=h,attempt=attempt,source=sha(__file__),free=shutil.disk_usage(J).free))
if __name__=='__main__':run(sys.argv[1])

