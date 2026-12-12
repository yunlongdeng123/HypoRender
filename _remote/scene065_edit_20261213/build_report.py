"""Compile the display JSON from verified remote receipts and selected media."""
import csv
import json
from pathlib import Path
from hashlib import sha256
from pull import D,ROOT,PAGE,write

def read(path):
    return json.loads(path.read_bytes())

def check():
    catalog=read(ROOT/'candidates.json')
    source=ROOT.parents[1]/catalog['source']
    with source.open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['scene_key']==catalog['scene_key']]
    assert len(rows)==29 and catalog['aliases']=={r['actor_alias']:r['track_id'] for r in rows}
    assert sha256(source.read_bytes()).hexdigest()==catalog['sha256']==read(ROOT/'registry.json')['catalog_sha']
    folder=D/'selected3'
    checks=D/'checks'
    release=read(checks/'release.json')
    evidence={}
    for key,h in release['files'].items():
        start='scene065_edit_20261213/selected/'
        if not key.startswith(start):
            continue
        short=key[len(start):]
        if short.endswith('.py') or short in ('candidates.json','registry.json'):
            path=ROOT/short
        elif short.startswith('selected3/'):
            path=D/short
        elif short.endswith('.json') and short!='plan.json':
            path=checks/short
        else:continue
        assert sha256(path.read_bytes()).hexdigest()==h,short
        evidence[short]=h
    snapshots=read(folder/'snapshots.json')
    motion=read(folder/'motion.json')
    assert snapshots['checkpoint']==release['checkpoint']
    assert snapshots['method_sha']==motion['method_sha']
    files={**snapshots['files'],**motion['files']}
    for name,record in files.items():
        f=PAGE/name
        assert f.stat().st_size==record['bytes'] and sha256(f.read_bytes()).hexdigest()==record['sha']
    delta={}
    for name,m in motion['clips'].items():
        changes=[i['delta'] for i in m['entries'] if i['delta']]
        assert len(changes)==m['frames']-1
        delta[name]=[f'{sum(vals)/len(vals):.2f}' for vals in zip(*changes)]
    for row in snapshots['rows']:
        if row['group']=='A3':row['group']='a3'
        for view in row['views'].values():
            stats=view['stats']
            assert stats['unresolved_pixels']+stats['repair_in_exposure']==stats['exposed_pixels']
            assert stats['outside_support_changes']==0
    data=json.dumps(dict(rows=snapshots['rows'],deltas=delta),separators=(',',':'))
    write(PAGE/'data.js',('window.results = '+data+';\n').encode())
    for name in ['registry_check','preparation','preflight','live_check','geometry','gpu_check',
                 'bridge_check','appearance_test','release','browser']:
        path=checks/(name+'.json')
        if name=='browser' and not path.exists():continue
        write(PAGE/'checks'/path.name,path.read_bytes())
    for name in ('motion','snapshots'):
        write(PAGE/'checks'/(name+'.json'),(folder/(name+'.json')).read_bytes())
    print('local and remote SHA matches',len(evidence),'display file hashes',len(files),'deltas',delta)
if __name__=='__main__':check()
