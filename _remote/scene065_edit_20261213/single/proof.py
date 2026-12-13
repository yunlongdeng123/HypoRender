"""Assemble verified local review evidence."""
from pathlib import Path
import json,sys
from receive import ART,PAGE,store,read,fetch,attach,export,sha
from pull_review import write

def main():
    page=PAGE/'single'
    art=ART.parent/'single'
    checks=page/'checks'
    base='single/r2'
    summary=read(checks/'manifest.json')
    files=[base+'/movement_audit.json',base+'/selected.json']
    has_anchors='candidate' in summary['cases']['a7_delete']['videos']
    if has_anchors:files.extend([base+'/qprobe/complete.json',base+'/qprobe/replay.json'])
    for role,info in summary['cases'].items():
        if 'recam' in info['videos']:
            files.append(base+'/outputs/'+role+'/recam/front/complete.json')
    if len([r for r in files if '/recam/' in r]):files.append(base+'/gate.json')
    for f,b in fetch(files):
        store(art/'checks'/f,b)
        target=Path(f).relative_to(base)
        if 'outputs' not in target.parts:store(checks/target,b)
    data=read(checks/'movement_audit.json')
    assert data['passed'] and data['checkpoint']==summary['checkpoint']
    crossing=[dict(actor=w['actor'],raw_start=w['raw_start'],raw_end=w['raw_end'],
                  x_start=w['first']['base']['cx'],x_end=w['last']['base']['cx'],map_displacement_m=w['map_displacement_m'])
              for w in data['crossing']]
    anchors=[]
    if has_anchors:
        evidence=export(base+'/evidence',art/'evidence')
        assert evidence['checkpoint']==summary['checkpoint'] and evidence['probe_sha256']==sha(checks/'qprobe/complete.json')
        attach(page/'evidence',art/'evidence')
        store(checks/'evidence.json',(art/'evidence/manifest.json').read_bytes())
        anchors=evidence['anchors']
    info=dict(anchors=anchors,crossing=crossing,experiment=(checks/'experiment.json').exists())
    store(page/'evidence.js',('window.sceneProof='+json.dumps(info,ensure_ascii=False,separators=(',',':'))+';\n').encode())
    print('Published anchors',len(anchors),'crossing',crossing)

if __name__=='__main__':main()
