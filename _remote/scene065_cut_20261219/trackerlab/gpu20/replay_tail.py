"""Recheck the preselected pulse outcomes after the nominal horizon."""
import braking as b

def main():
    assert __debug__
    b.sc=b.w.Scene()
    b.END=130
    name=b.names[1]
    b.history={name:b.w.read(b.J/'work'/name/'rollout.json')['states']}
    data=b.w.read(b.D/'braking.json')
    assert data['sha256'][name]==b.filehash(b.J/'work'/name/'rollout.json')
    assert data['runs'][b.names[0]]['counts'].get('clear',0)==0
    out=[]
    for row in data['runs'][name]['rows']:
        if row['partner']=='clear':
            out.append(b.pulse((name,row['start'],row['decel_mps2'],row['ticks'])))
    assert len(out)==4 and all(x['partner']=='a0' and x['end'] in (116,117) for x in out)
    b.w.write(b.D/'braking_tail.json',dict(
        parent=b.filehash(b.D/'braking.json'),source=b.filehash(b.D/'braking.py'),
        scope='Post-hoc continuation only for the 4 no-contact cases through raw115. No traffic reaction. Same actions and world.contacts, new horizon raw130.',
        name=name,rows=out,replay_script='replay_tail.py'))

if __name__=='__main__':main()
