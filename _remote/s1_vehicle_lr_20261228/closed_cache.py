"""Only close inactive, previously verified smoke duplicates. Resolve paths to immutable cloud objects."""
import subprocess,json,hashlib,os,shutil
from pathlib import Path
J=Path('/root/autodl-tmp/_wsjob')
root=J/'s1_vehicle_lr_20261228'
def live():
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def previous():
    for name in ('s1_vehicle_supervision_20261228','s1_vehicle_density_20261228','s1_h35_20261227'):
        base=J/name
        job=base/('coord/trials/z1/job' if name.startswith('s1_h35') else 'test/job')
        assert (job/'passed.json').is_file()
        for stage in ('test_R','replay','test_SH'):
            for f in sorted((job/stage).glob('*.pt')):
                if name.startswith('s1_h35') and f.name=='complete_000600.pt':continue
                if f.name.startswith(('complete_','restore_probe_complete')):yield base,f
def verify(base,f):
    cert=f.with_suffix('.cloud.json')
    c=json.loads(cert.read_bytes())['data']
    h=c['sha256'];size=c['bytes'];cloud=Path(c['path'])
    assert cloud==Path('/cloud/cloud-s3fs/HypoRender-065-20261219/_wsjob')/base.name/'states'/h/f.relative_to(base)
    m=json.loads(f.with_suffix('.pt.json').read_bytes())
    assert m['sha256']==h and m['bytes']==size
    assert f.stat().st_size==cloud.stat().st_size==size
    if not f.is_symlink():
        assert f.stat().st_nlink==1 and f.resolve().is_relative_to(base.resolve())
        assert sha(f)==sha(cloud)==h
        live()
        link=f.with_suffix('.temp_cloud_ref')
        link.symlink_to(cloud)
        assert link.resolve()==cloud.resolve()
        os.replace(link,f)
    assert f.resolve()==cloud.resolve() and f.stat().st_size==size
    return dict(path=str(f),cloud=str(cloud),sha256=h,bytes=size)
if __name__=='__main__':
    live()
    out=[]
    for base,f in previous():
        out.append(verify(base,f))
        print(f,shutil.disk_usage(J).free,flush=True)
    (Path(__file__).parent/'storage.json').write_text(json.dumps(dict(probes=out,total=sum(x['bytes'] for x in out),free=shutil.disk_usage(J).free),indent=1)+'\n')
