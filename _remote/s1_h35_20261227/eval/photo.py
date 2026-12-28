"""Real physical readouts. Same frozen H15 response, no milestone-dependent fits."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'s1_d_hires_20261227'))
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-2]})
from hires_color import *
torch.set_num_threads(1)
cv2.setNumThreads(1)
def run(tag):
    archive=read(A/'records/hires_color.json')
    views=n.cap.views()
    root=W/HERE.parent.name/'eval'/tag
    control=tag=='check'
    file=None if control else read(root/'manifest.json')
    m=vis.network()
    rows=[]
    for old in archive['views']:
        i=old['raw'];c=old['camera'];name=f'{i:03}_{c}.png'
        if control and i not in [44,119,194]:continue
        if not control and name not in file['files']:continue
        base=n.ROOT/'H15/corrected'/name
        other=base if control else root/'corrected'/name
        assert sha(base)==old['hashes']['H15']
        if not control:assert sha(other)==file['files'][name]['corrected']
        row=views[i,c];gt,valid=n.gt_for(row)
        preds=[cv2.imread(str(q),1)[:,:,::-1].copy() for q in (base,other)]
        r,objects=n.measure(row,gt,valid,preds)
        r['lpips']=lp(m,[gt,*preds],valid)
        for key in ['lpips','psnr','ssim_y','edge_err']:
            assert abs(old[key][-1]-r[key][0])<2e-5,(i,c,key,old[key][-1],r[key][0])
        rows.append(r)
    assert len(rows)==(9 if control else 12 if tag=='replay' else 117)
    cols=['psnr','ssim_y','lpips','edge_err','hf_err','border_mae','border_err']
    summary={k:{q:np.mean([r[q] for r in rows if q in r and k in ('all',r['camera'])],0).tolist() for q in cols if any(q in r and k in ('all',r['camera']) for r in rows)}for k in ('all',*CAMS)}
    print(tag,summary['all'],flush=True)
    save(HERE/'records'/('photo_'+tag+'.json'),dict(source=sha(__file__),weights=vis.WEIGHTS,trial=tag,base='H15',order=['H15','trial'],summary=summary,views=rows,manifest=None if control else sha(root/'manifest.json')))
if __name__=='__main__':run(sys.argv[1])
