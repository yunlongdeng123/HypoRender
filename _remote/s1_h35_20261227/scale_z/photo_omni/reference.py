"""One-time CPU LPIPS-Alex inference, paired with a full Z15 regression run."""
from shared import *
def main():
    old=by_id(omni['rows'])
    evalroot,m,ref,source=stage(15000)
    photo=z.mod('legacy_physical_photo',z.EVAL/'photo.py')
    assert photo.vis.WEIGHTS==ref['weights'] and not photo.torch.cuda.is_initialized()
    view=photo.n.cap.views();network=photo.vis.network();cv2=photo.cv2
    gt_files=read(RGB/'manifest.json')
    errors={};rows=[]
    def diff(name,x,y):errors.setdefault(name,[]).append(abs(x-y))
    for original in ref['views']:
        i,c=key(original)
        name=view_name(i,c)
        meta=old[i,c];row=view[i,c]
        assert meta['image_index']==3*i+z.CAM.index(c)
        np.testing.assert_allclose(meta['K'],np.diag([2.,2.,1.])@row['K'],rtol=0,atol=1.e-8)
        other=OMNI/'renders'/name;replay=evalroot/'corrected'/name
        assert meta['path']==str(other) and sha(other)==meta['sha256']
        assert sha(replay)==m['files'][name]['corrected']
        gt,valid=photo.n.gt_for(row)
        assert hashlib.sha256(gt.tobytes()).hexdigest()==gt_files['holdout/physical/'+name[:-4]+'.u8']
        images=[cv2.imread(str(p),1)[:,:,::-1].copy() for p in (other,replay)]
        assert hashlib.sha256(images[0].tobytes()).hexdigest()==meta['rgb']
        unit,_=photo.n.measure(row,gt,valid,images)
        unit['lpips']=photo.lp(network,[gt,*images],valid)
        assert set(original)==set(unit)
        out={}
        for k,val in unit.items():
            if isinstance(val,list):
                assert len(val)==2 and all(map(math.isfinite,val))
                out[k]=val[0]
                diff(k,val[1],original[k][1])
            else:
                assert val==original[k]
                out[k]=val
        rows.append(out)
        if len(rows)%15==0:print('replayed',len(rows),{k:max(errors[k]) for k in METRICS},flush=True)
    assert [key(r) for r in rows]==EXPECTED and len(rows)==117 and not photo.torch.cuda.is_initialized()
    audit={k:dict(n=len(vals),max_abs=max(vals),nonzero=int(np.count_nonzero(vals))) for k,vals in errors.items()}
    assert all(row['max_abs']<(2.e-5 if k=='lpips' else 1.e-12) for k,row in audit.items()),audit
    summary={c:{k:float(np.mean([r[k] for r in rows if k in r and c in ('all',r['camera'])])) for k in COLS
             if any(k in r and c in ('all',r['camera']) for r in rows)} for c in GROUPS}
    report=dict(source=sha(__file__),helper=sha(HERE/'shared.py'),pins={str(k):v for k,v in PINS.items()},status='PASS',
        experiment='OmniRe-noSMPL 40K',checkpoint=omni['checkpoint'],manifest=sha(OMNI/'complete.json'),views=rows,
        summary=summary,weights=ref['weights'],legacy=sha(z.EVAL/'photo.py'),regression=dict(checkpoint=m['checkpoint'],step=15000,
            photo=source,results=audit,all_identical=all(x['nonzero']==0 for x in audit.values())),
        resolution=[960,640],trained_on_all_597=omni['trained_on_all_597'],split=omni['split'],dynamic_time=omni['dynamic_time'],
        protocol=['Original OmniRe RGB PNGs, verified both encoded and decoded, 39 times per camera, no response fitting.',
            'Each view compared with the same native RGB and physical valid mask as eval/photo.py. PSNR over valid RGB pixels, SSIM-Y on 11x11 eroded support, LPIPS Alex v0.1 with invalid pixels set to 128 on both sides. Equal mean across views.'])
    save(REF,report)
    print('OMNI40_PASS',sha(REF),audit,summary,flush=True)
if __name__=='__main__':main()

