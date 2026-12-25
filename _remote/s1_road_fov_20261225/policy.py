"""Apply three historical selectors to identical calibrated inputs without changing training."""
from isolate import *
import numpy as np,cv2,io,ast
from PIL import Image
cv2.setNumThreads(1)
cfg=read(B/'config_C.json')
actors=cfg['dynamic_actor_ids']
assert actors==[2,3,4,8,10,11,12,13,14,18,19,20,21,23,24,26]
src=B/'base_code/front3_data.py'
assert sha(src)=='0ecdf4460ddac5d63483df7967e66bcafacb9d1540ad1b7d410fc4b285021d2d'
from types import SimpleNamespace
# Replay production lines 86-89 on CPU including 255 rewrite, independently check partition below.
tree=ast.parse(src.read_text())
nodes=[n for n in ast.walk(tree) if isinstance(n,(ast.Assign,ast.AugAssign)) and isinstance(n.value,ast.expr) and 86<=n.lineno<=89]
assert len(nodes)==4
snippet=compile(ast.Module(body=sorted(nodes,key=lambda n:n.lineno),type_ignores=[]),str(src),'exec')
def selections(v):
    def buf(k):
        p=Path(v[k]);d=p.read_bytes()
        assert hashlib.sha256(d).hexdigest()==v['input_sha256'][k]
        return io.BytesIO(d)
    lid=np.array(Image.open(buf('instance')))
    s=np.load(buf('semantic'),allow_pickle=False)
    lens=np.array(Image.open(buf('valid')))>0
    dep=np.load(buf('depth'))['depth']
    a=dict(self=SimpleNamespace(actors=actors),np=np,labels=lid,semantic=s,valid=lens.copy())
    exec(snippet,a)
    box=np.isin(lid,actors)
    veh=np.isin(s,range(13,19))
    masks=dict(outside=~lens,unknown=lens&(lid==255),unmodeled=lens&(lid!=0)&(lid!=255)&~box,
               box_road=lens&box&(s==0),box_other=lens&box&~veh&(s!=0),empty_vehicle=lens&(lid==0)&veh,
               empty_other=lens&(lid==0)&~veh&(s>10),actor=lens&box&veh,background=lens&(lid==0)&(s<=10))
    assert np.all(sum(masks.values())==1)
    eligible=masks['actor']|masks['background']
    assert np.array_equal(eligible,a['valid']) and np.array_equal(a['labels'],np.where(eligible,lid,255))
    dec4=lens&((lid==0)|box)
    dec6=lens&(lid!=255)&(s!=255)&((s<=10)|box)
    masks.update(lens=lens,dec4=dec4,dec6=dec6,dec9=eligible,removed=lens&~eligible,
                 known_removed=dec4&~eligible,road=lens&(s==0),road_removed=lens&(s==0)&~eligible,
                 depth=lens&(dep>0),depth_removed=lens&(dep>0)&~eligible,
                 person=lens&np.isin(s,[11,12]),known_road_a3=masks['box_road']&(lid==4))
    return masks

def canvas(x):return np.array(Image.fromarray(x).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))
def zone(x):return cv2.resize(x.astype('B'),(832,555),interpolation=cv2.INTER_NEAREST_EXACT)[38:518].astype(bool)
def main():
    fov=W/'s1_ablate_20261223/fov'
    index={(z['raw'],z['camera']):z for z in read(fov/'score_pred/quality.json')}
    views=Path(cfg['front3_views'])
    assert sha(views)==cfg['front3_views_sha256']
    rows=[];native=[]
    for v in read(views):
        i,c=v['raw'],v['camera']
        masks=selections(v)
        row=dict(raw=i,camera=c,held=i%5==4,count={k:int(x.sum()) for k,x in masks.items()})
        if c==CAMS[0]:
            path=f'0065{i:03d}.png'
            a=np.array(Image.open(B/'inputs/dynamic_masks/dynamic_mask_0'/path).convert('L').resize((480,320),Image.Resampling.NEAREST))>0
            assert not (B/'inputs/dynamic_masks/shadow_mask_0'/path).exists()
            b=np.load(B/f'cache/camera_{i:03d}.npz')['labels']
            native.append(dict(raw=i,foreground=int(a.sum()),labels_nonzero=int((b!=0).sum()),different=int((a!=(b!=0)).sum())))
        if row['held']:
            gt=np.array(Image.open(v['image']).convert('RGB'))
            assert sha(Path(v['image']))==v['sha256']
            y=np.array(Image.open(fov/'job/holdout/pred'/f'{i:03d}_{c}.png'))
            e=np.square(canvas(y).astype('d')-canvas(gt)).mean(2)
            assert abs(-10*np.log10(e.mean()/255**2)-index[i,c]['psnr'][1])<1e-5
            row['error']={'total':float(e.mean())}
            for key in ('outside','unknown','unmodeled','box_road','box_other','empty_vehicle','empty_other','actor','background','removed','known_removed'):
                row['error'][key]=float((e*zone(masks[key])).mean())
            assert abs(sum(list(row['error'].values())[1:10])-e.mean())<1.e-8
        rows.append(row)
    assert len({(r['raw'],r['camera']) for r in rows})==len(rows)==597 and len(native)==199
    result={}
    for c in CAMS:
        for held in (True,False):
            r=[x for x in rows if x['camera']==c and x['held']==held]
            assert len(r)==(39 if held else 160)
            u={k:sum(x['count'][k] for x in r) for k in r[0]['count']}
            d=dict(views=len(r),count=u,lens_fraction={k:n/u['lens'] for k,n in u.items()},
                   road_removed=u['road_removed']/u['road'],depth_removed=u['depth_removed']/u['depth'])
            if held:
                d['mse']={k:float(np.mean([x['error'][k] for x in r])) for k in r[0]['error']}
            result[c+('_held' if held else '_train')]=d
    train=[r for r in native if r['raw']%5!=4]
    save(A/'records/policy.json',dict(source=sha(Path(__file__)),views=sha(views),selector=sha(src),groups=result,
        native={k:sum(t[k] for t in train) for k in ('foreground','labels_nonzero','different')},native_train_pixels=len(train)*320*480,
        protocol='Dec4, Dec6 and Dec9 masks recomputed on identical 480x320 physical views and S1 160/39 split. Dec9 front is counterfactual only. Counts divided by lens-valid pixels. MSE contributions use all 832x480 canvas pixels. Direct global RGB coverage does not imply identity, component gradients or point visibility.'))
    save(D/'policy_rows.json',rows)
    for c in CAMS:
        d=result[c+'_train']
        print(c,{k:round(d['lens_fraction'][k]*100,3) for k in ('dec4','dec6','dec9','unmodeled','unknown','box_road','box_other','empty_vehicle','empty_other')})
if __name__=='__main__':main()
