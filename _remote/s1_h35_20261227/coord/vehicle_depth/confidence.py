"""Separate ZNCC confidence from offset magnitude, retaining failed attempts."""
from audit import *
from PIL import Image
import cv2
cv2.setNumThreads(1)
def image(path,digest):
    assert sha(path)==digest
    img=cv2.imread(str(path),1)
    canvas=np.array(Image.fromarray(img[:,:,::-1]).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()
    return canvas
def main(step):
    r,locations,g,cert=contract(step)
    a=b.mod('align',ALIGN)
    reg=read(b.B7/'records/registration.json')
    orig={z['name']:z for z in reg['rows'] if z.get('metrics')}
    trial=J/'scale_z'/str(step)/'eval'
    files=read(trial/'manifest.json')['files']
    stats={}
    def simple(f,r):
        return dict(ok=bool(f['ok'] and r['ok']),px=float(.5*(np.linalg.norm(f['xy'])+np.linalg.norm(r['xy']))),
            weakest_peak=min(f['peak'],r['peak']),smallest_margin=min(f['margin'],r['margin']),
            minimum_texture=min(f['texture'],r['texture']),edge=bool(f['edge'] or r['edge']),
            xy=[f['xy'],r['xy']])
    for row in r:
        key=row['name'];cams=[1,2 if row['pair']=='LF' else 3]
        patches=[]
        for j in cams:
            file=f'{key}_{j}.npz'
            assert sha(R/'ref'/file)==b.rays[file]
            with np.load(R/'ref'/file) as d:uv=d['canvas'][d['valid']]
            fname=f"{row['raw']:03}_{b.CAM[j-1]}.png"
            im=image(trial/'corrected'/fname,files[fname]['corrected'])
            patches.append(a.patches(a.gray(im),uv))
        z=simple(a.peak(*patches),a.peak(*patches[::-1]))
        h=orig[key]['metrics']['H15']
        prev=simple(h['f'],h['r'])
        for n,match in enumerate([prev,z],1):
            value=row['px'][n]
            assert match['ok']==(value is not None) and (not match['ok'] or abs(match['px']-value)<1.e-6)
        stats[key]=dict(actor=row['actor'],H15=prev,trial=z,n=row['usable'],passes=[p['good'] for p in row['depth']])
    def subset(rows):
        ok=[r for r in rows if r['trial']['ok']]
        def avg(f):return float(np.mean([f(r) for r in ok])) if ok else None
        return dict(n=len(rows),ok=len(ok),under2=sum(r['trial']['px']<=2 for r in ok),
            conf_px=avg(lambda v:v['trial']['px']),weakest_peak_mean=avg(lambda v:v['trial']['weakest_peak']),
            conditional_h15_trial_hits=[sum(r['passes'][j] for r in ok) for j in [0,1]],conditional_n=sum(r['n'] for r in ok))
    groups={name:subset([r for r in stats.values() if name in ('all',r['actor'])]) for name in ('all','a3','a7','a11','a17')}
    print(groups)
    output(HERE/f'zncc_{step}.json',dict(script=sha(__file__),input_hashes=cert,source=sha(b.B7/'records/registration.json'),groups=groups,units=stats,
       notes=['One 2D shift per direction fitted to common LiDAR-supported gray samples after blur. Canvas 832x480. Search +/-8px. Both directions require interior peak, peak >= .55, alternate gap >= .015 and texture SD >= 5. No maximum 2-pixel displacement test in ok.',
       'Failed attempt offsets retained to explain confidence rejection. Conditional hit counts are descriptive only. Full-set beam totals use every eligible group, including failed matches.']))
if __name__=='__main__':main(int(sys.argv[1]))
