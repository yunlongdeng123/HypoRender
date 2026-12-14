"""Independent full-sequence pixel checks, in the common 832x480 field of view."""
from pathlib import Path
import argparse,json
from hashlib import sha256
from PIL import Image
import numpy as np

CH='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
OLD=Path('/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam/merged/keep/CAM_FRONT')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def load(path,h,mask=False):
    assert sha(path)==h
    with Image.open(path) as im:
        if im.size==(480,320):
            im=im.resize((832,555),0 if mask else 2).crop((0,38,832,518))
        assert im.size==(832,480)
        return np.array(im,dtype=np.uint8 if mask else np.float32)
def stats(xs):
    v=np.asarray(xs,dtype=float)
    assert np.isfinite(v).all()
    return dict(mean=float(v.mean()),p95=float(np.percentile(v,95)),peak=float(v.max()))
def mae(x,y):return float(np.abs(x-y).mean())
def evaluate(root,case):
    base=root/'native'/case/'front'
    info=read(base/'complete.json')
    original=read(OLD/'complete.json')
    f=root/'outputs'/case/'recam/front/complete.json'
    result=read(f)
    assert info['checkpoint']==result['checkpoint']==original['checkpoint_sha256']==CH
    assert result['frames']==199 and len(result['windows'])==2 and result['gate_sha256']==sha(root/'gate.json')
    route=result['input_method']
    extra=read(root/'outputs'/case/route/'front/complete.json') if route!='native' else None
    windows=[]
    for start in (0,78):
        w=root/'recam'/case/'front'/route/str(start)/'formal/complete.json'
        assert sha(w)==result['windows'][int(start>0)]['complete']
        doc=read(w)
        assert doc['identity']['steps']==50 and doc['identity']['seed']==0 and doc['phase']=='formal'
        assert len(doc['calls'])==doc['finite_model_outputs']==50
        assert all(sha(a['path'])==a['sha256'] for a in doc['frames'])
        assert sha(doc['pair_path'])==doc['identity']['pair_sha256']
        windows.append(doc['frames'])
    arrays=[]
    step=result['join']['first_of_second']
    times=[]
    old=None
    for i,new in enumerate(result['rows']):
        data=info['rows'][i]
        assert data['raw']==new['raw']==i
        selected=windows[0][i] if i<step else windows[1][i-78]
        assert new['path']==selected['path'] and selected['sha256']==new['sha256'] and selected['key']==f'raw{i:03d}'
        folder=base/f'raw{i:03d}'
        def field(key,mask=False):
            return load(folder/(key+'.png'),data['files'][key+'.png'],mask)
        o=original['rows'][i]
        assert o['raw']==i
        old_rgb=load(o['frame_path'],o['frame_sha256'])
        native=field('native')
        incoming=load(extra['rows'][i]['path'],extra['rows'][i]['sha256']) if extra else native
        rgb=load(new['path'],new['sha256'])
        assert not np.array_equal(rgb,incoming) and not np.array_equal(rgb,old_rgb)
        row=dict(raw=i,input_difference=mae(rgb,incoming),unedited_recam_difference=mae(rgb,old_rgb))
        if case!='ego_right_1':
            tag=8 if case=='a7_delete' else 10
            crop=field('base_owner',True)==tag
            if tag==10:crop|=field('owner',True)==tag
            if tag==8:
                # Measure the exposed static portion. The original mask can include other visible objects after removal.
                crop &= field('owner',True)==0
            row['pixels']=int(crop.sum())
            if row['pixels']>=32:
                def dark(im):return float(np.mean(im[crop]@np.array([.299,.587,.114])<40))
                row.update(roi_mae=mae(rgb[crop],incoming[crop]),roi_vs_base=mae(rgb[crop],old_rgb[crop]),
                           dark_native=dark(native),dark_input=dark(incoming),dark_final=dark(rgb))
        if old is not None:
            d=dict(raw=i,output=mae(rgb,old[0]),input=mae(incoming,old[1]))
            d['excess']=d['output']-d['input']
            times.append(d)
        old=rgb,incoming
        arrays.append(row)
    assert len(arrays)==199 and len(times)==198 and abs(times[step-1]['output']-result['join']['cut_mae'])<1.e-5
    return dict(case=case,source_method=route,frames=len(arrays),camera='front',output_sha=sha(f),
                windows=result['windows'],seam={k:v for k,v in result['join'].items() if k!='overlap_mae'},
                temporal={k:stats([r[k] for r in times]) for k in ('input','output','excess')},
                top_excess=sorted(times,key=lambda v:-v['excess'])[:5],different_frames=len({v['sha256'] for v in result['rows']}),
                pixel_checks={k:stats([r[k] for r in arrays if k in r]) for k in arrays[-1] if k not in ('raw','pixels')},
                rows=arrays,temporal_rows=times)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('case',choices=['ego_right_1','a9_speed','a7_delete'])
    args=p.parse_args()
    report=evaluate(args.root.resolve(),args.case)
    path=args.root/'metrics'/(args.case+'.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1))
    print(report['case'],report['different_frames'],report['temporal'],report['seam'],report['top_excess'][:2])
if __name__=='__main__':main()
