"""Verify the original v1 projection manifests independently of scored JSONs."""
import hashlib,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
hard=H.parent/'s1_mechanism_20261231'
work=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231/probe_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    entries=[]
    for f in sorted(hard.glob('*_left_*.json')):
        x=json.loads(f.read_bytes())
        expected=x.pop('input')
        x.pop('scorer')
        assert x['order'].pop(0)=='native'
        def frame(i):
            p=work/(f.stem+'_'+str(i)+'.npy')
            return dict(raw=i,file=p.name,hash=sha(p))
        x['rows']=[frame(q['raw']) for q in x['rows']]
        raw=(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
        assert hashlib.sha256(raw).hexdigest()==expected
        target=work/f.name
        assert not target.is_symlink() and target.resolve()==target
        assert sha(target) in (expected,sha(f))
        entries.append((expected,target,raw,f))
    assert len(entries)==13
    if sys.argv[1:]==['--restore-verified']:
        for expected,target,raw,f in entries:
            if sha(target)!=expected:
                # Only a byte-identical report copy may be replaced. The
                # evaluated file remains in the repo and the report subfolder.
                assert sha(f)==sha(target)==sha(work/'report'/f.name)
                tmp=target.with_suffix('.restore')
                with tmp.open('xb') as out:out.write(raw)
                assert sha(tmp)==expected
                tmp.replace(target)
    assert all(sha(t)==h for h,t,_,_ in entries)
    print('13 v1 manifests verified, no projection arrays changed')
if __name__=='__main__':main()
