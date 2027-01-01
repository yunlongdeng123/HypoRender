"""CPU pairing on frozen sensor samples. No training and no access to sensors during conditioning.
The context-only estimator is an input sensitivity check, not a generative model.
"""
import sys,os,json,hashlib,argparse,shutil,io
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import handoff as h
from handoff import np,cv2
from collections import Counter,defaultdict
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
D=N/'finish25'
SUP=N/'editgeo/support'
ED=D/'edits'
OUT=D/'handoff'
PIN='194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'
CHECKS=(('a17',53,'CAM_FRONT_RIGHT'),('a3',99,'CAM_FRONT'),('a10',150,'CAM_FRONT_LEFT'),('a1',172,'CAM_FRONT_LEFT'))
def read(p):return json.loads(p.read_bytes())
def sha(p):return h.digest(p.read_bytes())
def key(x):return x['actor'],x['raw'],x['camera']
def pick(arr,i):return arr.reshape(-1,*arr.shape[2:])[i]
def inspect_condition(packet):
    raw,blank=(h.condition(packet,m) for m in ('keep','hole'))
    active=h.image_mask(packet)
    assert np.array_equal(raw,packet['rgb']) and not blank[active].any()
    assert np.array_equal(blank[~active],raw[~active])
    assert not np.any(packet['repair'] & packet['foreground'])
    assert np.array_equal(packet['protect'],~packet['repair'])
    assert np.array_equal(active[::2,::2],packet['repair'])
    challenge=h.composite(packet,255-raw)
    assert np.array_equal(challenge[~active],raw[~active]) and np.array_equal(challenge[active],255-raw[active])
    # Fixed context across both policies, no GT access. Four normalized image
    # filters fill from outside the mask. First supported scale wins.
    cm=packet['repair']
    ref=raw[::2,::2].copy()
    if not cm.any():return ref,ref,ref
    x=blank[::2,::2].astype('f')
    weight=(~cm).astype('f')
    todo=cm.copy()
    for size in (7,21,65,193,481):
        mass=cv2.boxFilter(weight,-1,(size,size),borderType=cv2.BORDER_CONSTANT)
        here=todo&(mass>=.05)
        if here.any():
            pred=cv2.boxFilter(blank[::2,::2].astype('f'),-1,(size,size),borderType=cv2.BORDER_CONSTANT)
            x[here]=pred[here]/mass[here,None]
            todo[here]=False
        if not todo.any():break
    if todo.any():x[todo]=ref[~cm].mean(axis=0)
    # No raw color inside hard-masked cells. Confidence is geometric, never fit
    # to the residual. All arms have the same writeback mask.
    soft=packet['confidence'].astype('f')[:,:,None]
    assert np.all((soft>=0)&(soft<=1))
    partial=soft*ref+(1.-soft)*x
    ans=[ref]
    for q in (partial,x):
        q=np.rint(q).clip(0,255).astype('u1')
        assert np.array_equal(q[~cm],ref[~cm])
        ans.append(q)
    return tuple(ans)

def flat(im):
    y=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    return ((im.max(2)-im.min(2)<=10)&(y>=64)&(y<=192)&
            ((cv2.blur(y*y,(7,7))-cv2.blur(y,(7,7))**2)<=9))[::2,::2]
def count(packet,arms,op,sensor):
    roi=sensor['reveal']
    chosen=roi if op=='delete' else sensor[op+'_reveal']
    loc=np.searchsorted(roi,chosen)
    assert np.array_equal(roi[loc],chosen)
    target=sensor['ref_rgb'][loc].astype('i2')
    zref=sensor['ref_z'][loc]
    mask=packet['repair']
    hit=pick(mask,chosen)
    d=np.stack([np.abs(pick(p,chosen).astype('i2')-target).sum(axis=1) for p in arms],axis=1)
    assert np.array_equal(d[~hit,0],d[~hit,2])
    out=Counter()
    out.update(exposed=int(packet['exposed'].sum()),candidate=int(mask.sum()),inside=int(packet['inside'].sum()),
               weak=int(packet['low_mass'].sum()),referenced=len(chosen),tested=int(hit.sum()),views=1)
    alpha,z=packet['geometry'][2:]
    verified_z=(pick(alpha,chosen)>=.5)&(abs(pick(z,chosen)-zref)<=.5+.01*zref)
    for name,v in [('depth_match',verified_z),('large',d[:,0]>=60),('accurate',d[:,0]<=15),
                   ('flat_gray',pick(flat(packet['rgb']),chosen)&(d[:,0]>=60))]:
        out[name]=int(v.sum());out[name+'_hit']=int((v&hit).sum())
    if op!='delete':
        for k in ['blocked','arrive','old']:
            x=sensor[op+'_'+k]
            out[k]=len(x);out[k+'_hit']=int(pick(mask,x).sum())
        out['blocked_overwritten']=int((pick(packet['geometry'][0],sensor[op+'_blocked'])>=.5).sum())
    for j,k in enumerate(['raw','soft','blank']):
        out[k+'_l1']=int(d[:,j].sum());out[k+'_hit_l1']=int(d[hit,j].sum())
        out[k+'_bad']=int((d[:,j]>=60).sum())
    out.update(blank_improves=int((d[:,2]<d[:,0]).sum()),blank_hurts=int((d[:,2]>d[:,0]).sum()))
    return out
def stats(rows):
    groups=defaultdict(Counter);by_object=defaultdict(Counter)
    for r in rows:
        for k in (r['op'],'shift' if r['op']!='delete' else 'removed'):
            groups[k].update(r['counts'])
        by_object[(r['op'],r['actor'])].update(r['counts'])
    del groups['removed']
    def summary(v):
        return dict(counts=v,**{metric:{k:(v[k+suffix]/(3*v[n]) if v[n] else None)
            for k in ('raw','soft','blank')} for metric,suffix,n in [('all_mae','_l1','referenced'),('masked_mae','_hit_l1','tested')]})
    return {k:summary(v) for k,v in groups.items()},{k+'/'+a:summary(v) for (k,a),v in by_object.items()}
def main(test,verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    assert sha(SUP/'manifest.json')==PIN
    src=N/'editgeo/G10' if test else ED
    path=src/'manifest.json'
    if test:
        assert sha(path)=='75a8897ba602d12fc10267efa915e123009028549ec8ca4efc9ed55dd2a14bc8'
    else:
        packets=read(OUT/'manifest.json')
        assert packets['checkpoint']==read(D/'done.json')['checkpoint']
        assert packets['source_manifest']==sha(path) and packets['script']==sha(Path(h.__file__))
    views={key(r):r for r in read(path)['rows']}
    support={key(r):r for r in read(SUP/'manifest.json')['rows']}
    assert len(support)==83 and (test or set(support)==set(views))
    rows=[]
    for k in (CHECKS if test else support):
        assert min(shutil.disk_usage(q).free for q in ('/',src,D))>10000000000
        r=views[k];s=support[k];results={}
        # Sensor data are not passed to the condition builder or predictor.
        if test:
            identity=h.read_edit(src,r,'identity')[1]
            deleted=h.read_edit(src,r,'delete')[1]
        for op in h.OPS:
            if test:
                rgb,g=h.read_edit(src,r,op)
                packet=dict(rgb=rgb,geometry=g,**h.masks(identity,deleted,g,r['ops']['identity']['camera_box']))
            else:packet=h.load_packet(src,OUT,r,op)
            results[op]=packet,inspect_condition(packet)
        with np.load(io.BytesIO(h.checked(SUP/s['file'],s['sha256'])),allow_pickle=False) as sensor:
            for op,(p,arms) in results.items():
                record=count(p,arms,op,sensor)
                rows.append(dict(actor=k[0],raw=k[1],camera=k[2],op=op,counts=record))
    totals,actors=stats(rows)
    for op,r in totals.items():print(op,r,flush=True)
    if test:return
    assert totals['delete']['counts']['referenced']==27553 and totals['shift']['counts']['referenced']==183
    assert len(views)*3==len(rows)==249 and len(actors)==42
    rec=dict(code=sha(Path(__file__)),source=sha(path),handoff=sha(OUT/'manifest.json'),sensor=PIN,
             totals=totals,actors=actors,rows=rows,checkpoint=packets['checkpoint'],
             masks_generated_without_reference=True,predictor='normalized_box_context_cpu',generative=False)
    h.publish(H/'pair.json',(json.dumps(rec,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode(),verify)
    print('PAIR_PASS',sha(H/'pair.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--test',action='store_true');g.add_argument('--verify',action='store_true')
    a=p.parse_args();main(a.test,a.verify)
