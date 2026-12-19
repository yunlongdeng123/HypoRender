"""Build a local file:// dashboard from audited JSON. The media directory is never published."""
import hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]/'deliverables/research/scene065_cut_20261219'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def build(names):
    data={};media={}
    for name in names:
        path=R/'checks'/(name+'.json')
        a=read(path)
        t=read(path.with_name(name+'_trace.json'))
        assert t['checks']==h(path) and set(t['cases'])==set(a['cases'])
        hashes=read(path.with_name(name+'_hashes.json'))
        for key,rec in a['cases'].items():
            assert rec['audit_sha']==hashlib.sha256(json.dumps(hashes[key],sort_keys=True,separators=(',',':')).encode()).hexdigest()
            video=t['media'][key]
            m=R/'media'/video['file']
            if m.exists():
                assert h(m)==video['sha256']
            elif '--require-video' in sys.argv:raise FileNotFoundError(m)
            media[video['file']]=video
            assert video['count']==len(t['cases'][key]['ticks'])
            assert video['count']==(rec['uniad']+1 if a['settings']['args'].get('diffuse') else rec['frames_per_view'])
            assert t['cases'][key]['inputs_checked']==rec['uniad']
            rec.update(t['cases'][key])
        data[name]=dict(cases=a['cases'],contrast=a['contrast'],settings=a['settings']['args'])
    if 'native115' in data and 'clean115' in data:
        assert data['native115']['cases']['base']['rows']==data['clean115']['cases']['base']['rows']
    report={'groups':data,'lines':t['lines']}
    if 'diff115' in data:
        meta=read(R/'checks/paired_front.json')
        if '--require-video' in sys.argv:assert h(R/'media'/meta['file'])==meta['sha256']
        media[meta['file']]=meta
        report['matched']=read(R/'checks/matched.json')
        report['paired']=meta
    (R/'results.js').write_bytes(('window.STUDY='+json.dumps(report,separators=(',',':'),allow_nan=False)+';\n').encode())
    (R/'checks/media.json').write_bytes(json.dumps(media,indent=1).encode())
    print(len(media),'videos, bytes',sum(m['bytes'] for m in media.values()),'frames',sum(m['count'] for m in media.values()),'js',(R/'results.js').stat().st_size)
if __name__=='__main__':build([k for k in sys.argv[1:] if not k.startswith('--')] or ['native115','clean115','diff115','gate115','main1','pose1'])
