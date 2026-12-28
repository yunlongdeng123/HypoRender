"""Original 832 x 480 canvas, scene-065, 199 times. CPU only.

Use the hyporender-cpu interpreter with -Bu. --check replays all historical routes
and exercises the extra-method code with an exact native-S1 identity control.
--score also verifies Z35 image hashes, the formal checkpoint receipt and pairing.
No archives or checkpoints are created or deserialized by this program.
"""
import sys, os, time, resource, argparse, inspect, csv, io, json, re, hashlib
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
ORIGINAL=PROJECT.parent/'scene065_consistency_20261221'
WORK=Path('/root/autodl-tmp/_wsjob')
OLD=WORK/ORIGINAL.name
ALL=OLD/'omni/all'
ROOT=WORK/PROJECT.name/'scale_z/full'
PINS={
    ORIGINAL/'omni_score.py':'df5f7ccbf32c02caef6d4f4be325d6515b1c472d737d7a21e0b53271031926ca',
    ORIGINAL/'geometry.py':'81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf',
    ORIGINAL/'omni_map.py':'8928c2d05f18328509259d370258d4532adf205e8c772e7226f682fd1ea00a02',
    ORIGINAL/'evaluate.py':'086f3a63dab65c2869e59a55b9d4979735f96637ee2895530e33a184ea52092d',
    ORIGINAL/'control.py':'33ad85444ae1762406fc32d57568979be0873339e698956c885ba9e2c40a293b',
    ORIGINAL/'alignment.py':'44a2b7a1a637c0ea8b0556aea53e609e90a0ffc085b33e7890f9fbf001defc65',
    ORIGINAL/'summarize.py':'3e2e7cf254f9ccf0bb17f5b9c161251d871b8c553ddb049c0c4fd265efc6c6bd',
    OLD/'motion/index.json':'f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb',
    OLD/'omni/plan.json':'9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66',
    ALL/'inputs.json':'1801587487162d395d599f9e64a679d8ab8c4d533b252395763dceac85d8c4d0',
    ALL/'observations.csv':'9f0effc5f5ce647ecbbd6890d9c83f0a0ac3ca274a5bb0b5fac636b3fc301cce',
    ALL/'consistency.json':'25c43168028dc42996590eb90c0d7408c1ba31a93344ac99a43e74c3530dfaaa',
    ALL/'verified.json':'4cf3f902c68c9c56e06a6671d2e9677c49460d983c812b1e02d07a46a7cee211',
    WORK/'S1_front3_recam199_20261211/recam/prepare_inputs.py':'9b688d37350e4cdb634e029f09a49010ecf4055ca3740d45f7239bd01ce74f65',
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
if not __debug__:raise RuntimeError('Run without Python optimization')
for path,want in PINS.items():assert sha(path)==want,path
sys.path.insert(0,str(ORIGINAL))
import omni_score as legacy
import numpy as np
import cv2
cv2.setNumThreads(1)
assert Path(legacy.__file__)==ORIGINAL/'omni_score.py' and legacy.O==OLD/'omni'
assert 'torch' not in sys.modules
NAMES=('real','S1_35K','OmniRe_40K','Z35')
IDX=(0,1,4)
ARCHIVE=read(ALL/'consistency.json')
assert ARCHIVE['program']==PINS[ORIGINAL/'omni_score.py']
assert ARCHIVE['routes']==['real','native','recam','recon_recam','omni']
assert read(ALL/'verified.json')['files']['consistency.json']==PINS[ALL/'consistency.json']

def replay():
    # Use the archived scoring function verbatim through CSV construction.
    # Its filesystem-writing tail is never compiled.
    source=inspect.getsource(legacy.score)
    mark="    csvfile=out/'observations.csv'"
    assert source.count(mark)==1
    text=source.split(mark)[0]+"    return rows,groups,buf.getvalue().encode()\n"
    ns=vars(legacy).copy()
    exec(compile(text,str(ORIGINAL/'omni_score.py'),'exec'),ns)
    rows,groups,payload=ns['score']('all')
    assert groups==ARCHIVE['groups']
    assert payload==(ALL/'observations.csv').read_bytes()
    assert len(rows)==ARCHIVE['matched_support_rows']==702
    assert sum(x['n'] for x in rows)==ARCHIVE['tot_points']==283327
    assert len({(x['raw'],x['pair']) for x in rows})==398
    return rows

def validate_manifest(record):
    expected={f'{raw:03}_{camera}.png' for raw in range(199) for camera in legacy.CAM.values()}
    assert record['views']==597 and set(record['files'])==expected
    assert all(re.fullmatch('[0-9a-f]{64}',s) for s in [record['checkpoint'],*record['files'].values()])

def manifest():
    rec=read(ROOT/'manifest.json')
    validate_manifest(rec)
    proof=read(ROOT.parent/'35000/receipt.json')
    assert proof['status']=='Z_TRAIN_COMPLETE' and proof['kind']=='formal'
    assert proof['last']==proof['counters']['optimizer_updates']==35000 and not proof['counters']['smoke']
    assert rec['checkpoint']==proof['sha256']==proof['states']['35000']
    if 'source' in rec:
        assert rec['source']==sha(HERE/'export_legacy.py')
    if 'calibration' in rec:
        pre=read(HERE/'preflight.json')
        assert rec['calibration']==pre['calibration_from'] and rec['world']==pre['pins']['world']
    if 'canvas' in rec:assert rec['canvas']==[832,480] and rec['resolution']==[480,320]
    return rec

def paired(rows,rec):
    # Score the candidate independently of the original array's reduction order.
    # The identity-control path decodes archived S1 pixels in place of the new arm.
    source=read(ALL/'inputs.json')
    book={(r['raw'],r['camera']):r['images'] for r in source['rows']}
    index=read(OLD/'motion/index.json')
    assert index['script']==PINS[ORIGINAL/'geometry.py']
    result=[]
    for raw in range(199):
        real={};pred={}
        for c,camera in legacy.CAM.items():
            old=book[raw,camera]
            def decode(p,h):
                b=legacy.check(p,h)
                assert b.startswith(b'\x89PNG\r\n\x1a\n')
                img=cv2.imdecode(np.frombuffer(b,np.uint8),-1)
                assert img.dtype==np.uint8 and img.shape==(480,832,3),p
                return img
            real[c]=decode(old['real']['path'],old['real']['sha256'])
            if rec is None:
                new=decode(old['native']['path'],old['native']['sha256'])
            else:
                name=f'{raw:03}_{camera}.png'
                new=decode(ROOT/'canvas'/name,rec['files'][name])
            pred[c]=[new]
        item=index['rows'][raw]
        assert item['raw']==raw
        data=legacy.check(OLD/f'motion/{raw:03}.npz',item['sha256'])
        with np.load(io.BytesIO(data),allow_pickle=False) as packet:
            for side,pair in legacy.SIDES.items():
                p=packet[pair]
                if not len(p):continue
                a,b=p[:,:2],p[:,2:4]
                f,s=pred[1][0],pred[side][0]
                distances=np.mean(abs(legacy.sample(f,a)-legacy.sample(s,b)),axis=1)
                diff=(legacy.interp(f,a)-legacy.interp(s,b))-(legacy.interp(real[1],a)-legacy.interp(real[side],b))
                for actor in np.unique(p[:,4]):
                    sel=p[:,4]==actor
                    name=legacy.aliases.get(int(actor),'static')
                    old=rows[len(result)]
                    assert (raw,pair,name,int(sel.sum()))==tuple(old[k] for k in ('raw','pair','group','n'))
                    r={k:old[k] for k in ('raw','pair','group','n')}
                    r['mae']=[old['mae'][k] for k in IDX]+[float(distances[sel].mean(dtype='d'))]
                    r['residual']=[old['residual'][k] for k in IDX]+[float(np.mean(abs(diff[sel])))]
                    r['px']=None;r['samples']=0
                    if name!='static':
                        q=legacy.shifts(pred,side,p,sel)
                        r['samples']=q['samples']
                        assert ('estimates' in q)==(old['px'] is not None)
                        if old['px'] is not None:
                            v,=q['estimates']
                            r['px']=[old['px'][k] for k in IDX]+[v['px'] if v['ok'] else None]
                    if rec is None:
                        assert r['mae'][1]==r['mae'][3]
                        assert abs(r['residual'][1]-r['residual'][3])<1.e-9
                        assert r['px'] is None or r['px'][1]==r['px'][3]
                        for name in ('mae','residual','px'):
                            if r[name] is not None:r[name].pop()
                    result.append(r)
    assert len(result)==len(rows)
    return result

def verified_rows():
    # Reuse only the byte-for-byte audit of this exact source and archive. The
    # CSV stores blanks for failures and for non-eligible patches, distinguish
    # those via the original four-route unfiltered input as omni_verify.py does.
    proof=HERE/'score_all_check.json'
    if not proof.is_file() or read(proof)['source']!=sha(__file__):return replay()
    r=read(proof)
    assert r['status']=='OLD_REPLAY_EXACT' and r['legacy_csv']==ARCHIVE['csv']
    assert r['legacy_consistency']==PINS[ALL/'consistency.json']
    old=legacy.read(OLD/'joined_r/light/paired_routes.json',ARCHIVE['baseline'])
    originals=legacy.read(OLD/'joined_r/all/results.json',old['result_sha256'])['rows']
    rows=[]
    source=csv.DictReader(io.StringIO((ALL/'observations.csv').read_text()))
    for row,q in zip(source,originals,strict=True):
        v=dict(raw=int(row['raw']),pair=row['pair'],group=row['actor'],n=int(row['points']))
        assert all(v[k]==q[k] for k in v)
        for key in ('mae','residual','px'):
            v[key]=[float(row[key+'_'+name]) if row[key+'_'+name] else None for name in legacy.ROUTES]
        if not q['shift'] or 'estimates' not in q['shift']:
            assert not any(x is not None for x in v['px'])
            v['px']=None
        rows.append(v)
    assert len(rows)==702
    return rows

def groups_for(row):
    result=legacy.group(row)
    split='held' if row['raw']%5==4 else 'fit'
    tag='static' if row['group']=='static' else 'vehicle'
    result.append(tag+'_'+row['pair']+'_'+split)
    if tag=='vehicle':
        result.append(row['group']+'_'+split)
        if row['group']!='a19':
            result+=['without_a19_'+split,'without_a19_'+row['pair'],'without_a19_'+row['pair']+'_'+split]
    return result

def measures(x):
    return dict(mean=x.mean(axis=0).tolist(),p95=np.percentile(x,95,axis=0).tolist())

def differences(rows,values):
    return dict(mean=float(values.mean()),lower=int((values<0).sum()),
            ci95=legacy.interval(rows,values) if len({x['raw'] for x in rows})>6 else None)

def common(rows,indices):
    eligible=[r for r in rows if all(r['px'][i] is not None for i in indices)]
    ids=[NAMES[i] for i in indices]
    if not eligible:return dict(n=0,names=ids)
    a=np.array([[r['px'][i] for i in indices] for r in eligible])
    item=dict(n=len(eligible),names=ids,**measures(a))
    if 3 in indices:
        for i in (1,2):
            if i in indices:item['Z_minus_'+NAMES[i]]=differences(eligible,a[:,indices.index(3)]-a[:,indices.index(i)])
    return item

def aggregate(rows,count):
    eligible=[r for r in rows if r['px'] is not None]
    selected=[r for r in rows if r['n']>=30]
    assert len(eligible)<=len(selected)
    out=dict(raw_units=len(rows),n=len(selected),frames=len(set(x['raw'] for x in selected)),
             points=sum(x['n'] for x in selected))
    if not selected:return out
    for key in ('mae','residual'):
        a=np.asarray([x[key] for x in selected])
        out[key]=measures(a)
        if count==4 and len(selected)>=7:
            for i in (1,2):
                out[key]['Z_minus_'+NAMES[i]]=differences(selected,a[:,3]-a[:,i])
    if selected[0]['group']=='static':return out
    n=len(eligible)
    out['eligible']=n
    q=np.array([[r['px'][i] if r['px'][i] is not None else np.inf for i in range(count)] for r in eligible]).reshape(n,count)
    success=np.isfinite(q).sum(0)
    ok2=(q<=2.).sum(0)
    out.update(matched=success.tolist(),within2=ok2.tolist(),failed=(n-success).tolist(),
               rate=(success/n).tolist() if n else None,rate_within2=(ok2/n).tolist() if n else None,
               base=common(eligible,[0,1,2]),shared=common(eligible,list(range(count))))
    if count==4:
        out.update(three_models=common(eligible,[1,2,3]),Z_omni=common(eligible,[2,3]),
            Z_s1=common(eligible,[1,3]))
    return out

def summary(rows,count):
    grouped={}
    for row in rows:
        for key in groups_for(row):grouped.setdefault(key,[]).append(row)
    result={g:aggregate(rr,count) for g,rr in grouped.items()}
    # The old three-way intersection stays visible, even after adding Z35.
    for g,legacy_group in ARCHIVE['groups'].items():
        q=result[g]
        if not legacy_group:
            assert not q['n']
            continue
        assert all(q[k]==legacy_group[k] for k in ('n','frames','points'))
        for key in ('mae','residual'):
            for stat in ('mean','p95'):
                ref=[legacy_group[key][stat][i] for i in IDX]
                np.testing.assert_allclose(q[key][stat][:3],ref,rtol=0,atol=1e-12)
        if 'eligible' in legacy_group:
            assert q['eligible']==legacy_group['eligible']
            assert q['matched'][:3]==[legacy_group['matched'][i] for i in IDX]
            for stat in ('n','mean','p95'):
                assert q['base'].get(stat)==legacy_group['base'].get(stat)
    v=result['vehicle']
    assert (v['eligible'],v['matched'][:3],v['base']['n'])==(242,[236,193,205],181)
    assert result['vehicle_held']['eligible']==48 and result['vehicle_fit']['eligible']==194
    assert result['without_a19']['eligible']==180
    return result

def table(rows,count):
    result=io.StringIO()
    writer=csv.writer(result)
    writer.writerow(['raw','pair','actor','points','s1_fit','valid_shift_samples','eligible']+
        [k+'_'+name for k in ('mae','residual','px') for name in NAMES[:count]])
    for r in rows:
        writer.writerow([r['raw'],r['pair'],r['group'],r['n'],int(r['raw']%5!=4),r['samples'],int(r['px'] is not None)]
           +r['mae']+r['residual']+(r['px'] or [None]*count))
    return result.getvalue().encode()

def save(path,payload):
    if path.exists() and path.read_bytes()==payload:return
    part=path.with_name('.'+path.name+'.tmp.'+str(os.getpid()))
    with part.open('xb') as f:f.write(payload)
    os.replace(part,path)
    assert path.read_bytes()==payload

def run(check):
    tic=time.monotonic()
    rec=None if check else manifest()
    fmt=3 if check else 4
    inputs=replay() if check else verified_rows()
    rows=paired(inputs,rec)
    g=summary(rows,fmt)
    actor_names=sorted({r['group'] for r in rows if r['group']!='static' and r['n']>=30})
    actor_means={k:np.mean([g[a][k]['mean'] for a in actor_names],axis=0).tolist() for k in ('mae','residual')}
    out=dict(status='OLD_REPLAY_EXACT' if check else 'Z35_SCORED',source=sha(__file__),
        scene='scene-065',routes=NAMES[:fmt],canvas=[832,480],times=199,views_per_method=597,
        S1_fit=160,S1_holdout=39,OmniRe_fit=199,groups=g,actors=actor_names,equal_actor_means=actor_means,
        legacy_consistency=PINS[ALL/'consistency.json'],legacy_csv=ARCHIVE['csv'],legacy_sources={str(k):v for k,v in PINS.items()},
        rows=len(rows),raw_pairs=len(set((r['raw'],r['pair']) for r in rows)),total_beams=sum(r['n'] for r in rows),
        motion_index=PINS[OLD/'motion/index.json'],omni_checkpoint=legacy.CK,
        protocol=[
        'Legacy 199-time original path. 480x320 physical input, PIL bilinear resize to 832x555, center crop y=38 to 832x480. Separate from the 960x640 39-time primary holdout. Pixel distances and denominators are not interchangeable.',
        'Suffix fit is raw%5!=4, held is raw%5==4, both relative to S1 and Z. OmniRe fitted all 199. LF is front/left, FR is front/right. Exactly one vote per raw/pair/actor or static unit with at least 30 frozen motion-compensated common returns.',
        'MAE is mean absolute 8-bit color difference from OpenCV bilinear sampling. Residual is mean absolute error of signed front-minus-side color relative to the real pair with legacy double-precision bilinear interpolation. Real residual is zero by construction.',
        'Registration eligibility requires at least 30 common returns after the 11-pixel alignment margin. Both directions must be off the search edge, peak >=.55, margin >=.015 and texture >=5. Displacement is the average forward/reverse 2D length, in legacy pixels. Not a 3D error.',
        'Matched and within2 use every eligible unit as denominator. Failed estimates count as misses. base conditions on successful real, S1_35K and OmniRe_40K. shared uses every listed method. Legacy recam variants are replay checks only and do not restrict shared.',
        'Means and P95 in each named registration intersection use that intersection alone. Z-minus-reference intervals use the original 10-frame block resampling, 5000 draws, seed 65021. Lower is better for errors.',
        'The fixed motion files, original camera support, raw sequence and identities are reused. No fit or new masking is performed in this scorer.'])
    if check:
        out.update(legacy_routes_replayed=legacy.ROUTES,all_legacy_groups_exact=True,
            archived_images_checked=5*597,native_identity_control='S1 native redecoded as an extra method, all 702 units reconciled. No Z35 score in this audit.')
        dest=HERE/'score_all_check.json'
    else:
        payload=table(rows,fmt)
        save(HERE/'score_all_rows.csv',payload)
        out.update(trial_manifest=sha(ROOT/'manifest.json'),checkpoint=rec['checkpoint'],
            train_receipt=sha(ROOT.parent/'35000/receipt.json'),rows_sha256=hashlib.sha256(payload).hexdigest(),
            calibration=rec.get('calibration'),world=rec.get('world'),exporter=rec.get('source'),
            Z35_appearance='Frozen H15 response on native 480 before canvas conversion' if rec.get('calibration') else 'not stated')
        dest=HERE/'score_all.json'
    out.update(wall_seconds=time.monotonic()-tic,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(dest,(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
    print('COMPLETE',dest,sha(dest),round(out['wall_seconds'],3),out['peak_rss_kib'],flush=True)
    for name in ('vehicle','vehicle_held','vehicle_fit','without_a19','vehicle_LF','vehicle_FR'):
        q=g[name]
        print(name,q['eligible'],q['matched'],q['within2'],q['shared'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    actions=ap.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check',action='store_true')
    actions.add_argument('--score',action='store_true')
    run(ap.parse_args().check)

