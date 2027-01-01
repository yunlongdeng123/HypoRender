"""Reduce pinned scoring blocks. Sensor pixels are used only for measurement."""
import hashlib,os,sys,json,shutil,io
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from handoff import cv2,np,publish,checked,relative,read_edit,load_packet
from pair import N,D,SUP,ED,OUT,PIN,CHECKS,key,read,sha
R=N/'review20'
def metric(v,co,name):
    s=v['models'][name];b=s['background']
    e=s['common14'];q=e['actors_equal']
    assert q['n']==14 and sum(r['n'] for r in e['by_actor'].values())==2079
    return dict(body=q['target_lpips'],context=q['context_lpips'],psnr=q['target_psnr'],ssim=q['target_ssim_y'],
        full=s['whole']['lpips'],outside=b['outside']['psnr'],gray=b['near']['gray_pct'],gray_count=b['near']['gray'],
        near=b['near']['pixels'],outside_gray=b['outside']['gray_pct'],
        cameras={k:row['near'] for k,row in b['by_camera'].items()},
        good=v['registration']['legacy_832']['vehicles']['all']['models'][name]['le2'],
        fast=co['fast']['models'][name]['target_lpips'],hard=co['left_only']['models'][name]['target_lpips'],
        actors={a:[x['target_lpips'],x['context_lpips'],x['n']] for a,x in e['by_actor'].items()})
def detail(old,new):
    counts=Counter()
    for f,p in old['provenance']['blocks'].items():
        if not f.startswith('block_'):continue
        assert Path(f).name==f
        a=json.loads(checked(R/'score'/f,p))
        b=json.loads(checked(D/'score'/f,new['provenance']['blocks'][f]))
        for x,y in zip(a['frames'],b['frames'],strict=True):
            assert all(x[k]==y[k] for k in ['raw','camera','gt_rgb','ssim_centers'])
            assert x['background']['pixels']==y['background']['pixels']
            counts['frames']+=1
        for u,v in zip(a['objects'],b['objects'],strict=True):
            assert u['index']==v['index']
            x,y=u['scores'],v['scores']
            assert all(x[k]==y[k] for k in ['actor','raw','camera','region_hash','xyxy','pixels','pixels_480'])
            counts['objects']+=1
            if x['actor'] in old['protocol']['common14'] and x['pixels_480']>=128:counts['common']+=1
    assert counts==dict(frames=597,objects=2517,common=2079),counts
    return counts
def samples(verify):
    recs={key(q):q for q in read(ED/'manifest.json')['rows']}
    cases=[]
    for actor,i,cam in CHECKS:
        r=recs[actor,i,cam]
        rgb,before=read_edit(ED,r,'identity')
        anchor=before[0]>.2
        packets={op:load_packet(ED,OUT,r,op) for op in ['delete','left','right']}
        for p in packets.values():anchor|=p['geometry'][0]>.2
        y,x=np.nonzero(anchor)
        assert len(y)
        span=int(max(200,1.35*(x.max()-x.min()+1),1.35*(y.max()-y.min()+1)*1.5))
        w=min(480,(span+2)//3*3);h=2*w//3
        x0=int(np.clip((x.min()+x.max()-w)//2,0,480-w))
        y0=int(np.clip((y.min()+y.max()-h)//2,0,320-h))
        crop=np.s_[y0*2:(y0+h)*2,x0*2:(x0+w)*2]
        section=np.s_[y0:y0+h,x0:x0+w]
        # One side-by-side contact sheet and one bitplane for the offline viewer.
        panels=[rgb[crop]]+[p['rgb'][crop] for p in packets.values()]
        masks=np.hstack([p['repair'][section] for p in packets.values()])
        overlay=np.zeros((h,w*3,4),'u1')
        overlay[masks]=[44,224,189,255]
        filename=f'{actor}_{i}'
        px=np.hstack(panels)
        media={}
        for suffix,img in [('.png',px),('_mask.png',overlay)]:
            ok,b=cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGBA2BGRA if img.shape[-1]==4 else cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,5]);assert ok
            result=D/'cards'/(filename+suffix)
            publish(result,b.tobytes(),verify)
            media[result.name]=sha(result)
        cases.append(dict(actor=actor,raw=i,camera=cam,rect=[x0,y0,w,h],media=media,
                          selected=[int(p['repair'].sum()) for p in packets.values()]))
    return cases
def main(verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert min(shutil.disk_usage(p).free for p in ('/',N,H))>10000000000
    cv2.setNumThreads(1)
    old=json.loads(checked(R/'score/summary.json','8e0701b8a8de5007f3cfc50ef6d8143d5f51eabc807d39dce0fe256a67cc13c3'))
    a=read(R/'score/cohorts.json');b=read(D/'score/cohorts.json');new=read(D/'score/summary.json')
    assert a['summary_sha256']==sha(R/'score/summary.json') and b['summary_sha256']==sha(D/'score/summary.json')
    assert a['keys']==b['keys'] and a['fast']['n']==b['fast']['n']==555 and a['left_only']['n']==b['left_only']['n']==75
    x=old['provenance']['contract'];y=new['provenance']['contract']
    assert all(x[k]==y[k] for k in ('fixed','prior','raws','scores','support','source','grid_offset'))
    for name in ['G10','Omni40']:assert metric(old,a,name)==metric(new,b,name)
    models={n:metric(old,a,n) for n in ('G10','F20','Omni40')}
    models['F25']=metric(new,b,'F25')
    counts=detail(old,new)
    done=read(D/'done.json');audit=read(D/'audit.json');pair=read(H/'pair.json')
    assert audit['updates']==25000 and done['audit']==sha(D/'audit.json')
    assert y['checkpoint']==done['checkpoint']==audit['formal']['checkpoint_sha256']==pair['checkpoint']
    assert pair['source']==sha(ED/'manifest.json') and pair['sensor']==PIN
    assert pair['handoff']==sha(OUT/'manifest.json')
    cases=samples(verify)
    manifest=read(ED/'manifest.json')
    assert all(r['ops']['delete']['owner']==0 for r in manifest['rows'])
    res=dict(status='PASS',model=models,matched=counts,training=audit,done=done,cache=read(D/'dedup.json'),
        latest=read(D/'F25.json'),pairs=sha(H/'pair.json'),sources={'20K':a['summary_sha256'],'25K':b['summary_sha256'],
        'edits':pair['source'],'handoff':pair['handoff'],'support':PIN,'report_data':sha(Path(__file__))},
        cards=cases,edits=dict(views=len(manifest['rows']),actors=len(set(r['actor'] for r in manifest['rows'])),
            delete_max=max(r['ops']['delete']['owner'] for r in manifest['rows']),
            base_max=max(r['ops']['identity']['max_error'] for r in manifest['rows']),
            max_xyz_error=max(float(np.max(np.abs(np.subtract(r['ops'][op]['measured_m'],r['ops'][op]['offset_m']))))
              for r in manifest['rows'] for op in ('left','right'))))
    publish(H/'results.json',(json.dumps(res,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode(),verify)
    print('RESULTS_PASS',sha(H/'results.json'),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    main(bool(sys.argv[1:]))
