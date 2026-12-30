"""Scene 065. CPU contact sheets for the frozen 10K deletion plan.

    CUDA_VISIBLE_DEVICES='' taskset -c 3 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB contact_review.py --dry-run
    # After delete_10k.json is available, use --write, then --verify.
Dry-run encodes and decodes the three available real columns only, all in RAM.
"""
from pathlib import Path
import io,os,sys,argparse,math,hashlib,json,tempfile,re
if not __debug__:raise RuntimeError('Assertions must be enabled')
os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
sys.dont_write_bytecode=True
if os.nice(0)<19:os.nice(19-os.nice(0))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
sys.path.insert(0,str(HERE))
import score_photo as sp
import deletion_check as dc
from PIL import Image,ImageFont,ImageDraw,features
np,cv2,e=sp.np,sp.cv2,sp.e
J=sp.N;OUT=J/'score/panels'
read,sha,digest=e.read,e.sha,e.digest
assert sp.SRC==HERE/'score_photo.py' and Path(dc.__file__)==HERE/'deletion_check.py'
assert sha(sp.SRC)=='be31fc4cbdfa191da0abce16d475b347d377d5c2c028a96a5d6902b6597d372f'
assert sha(Path(dc.__file__))=='8bab2535be56c5ba986ff88585bf5947ae8e42957356caa3e215017f95270a79'
assert features.check('webp') and not cv2.ocl.useOpenCL()
PLAN=J/'delete_plan.json'
EXTRA=[(3,79,0,'正前黑车与既有补标区'),(2,129,2,'右前视野边缘的相邻车辆'),(20,154,0,'黑色皮卡与邻车重叠')]
COLUMNS=['gt','gt_outline','F10','I10','I10_deleted']
LABELS=['实拍','身份轮廓','上轮 F10','本轮 I10','I10 删除目标后']
# DejaVu fonts are installed on the compute host. The Chinese captions below
# use small inline vector glyphs, so no font pack or web asset is required.
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans'
def font(s,b=True):return ImageFont.truetype(FONT+('-Bold' if b else '')+'.ttf',s)
INK='#f3f7fa';MUTED='#afbed1';ACCENT='#69e4cb';WARN='#ffd08b'
GLYPH={
 '身':'9,1 8,3|5,13 5,3 15,3 15,17 13,18|5,6 15,6|5,9 15,9|2,13 14,12|18,8 13,13 7,16 2,18',
 '份':'1,10 4,6 6,1|4,7 4,18|7,9 10,5 11,2|14,2 16,6 19,9|8,10 16,10 15,17 13,18|11,10 10,14 7,18',
 '实':'9,1 10,3|2,7 2,4 18,4 17,7|5,7 8,9|4,10 7,12|12,6 11,12 9,15 6,17 2,18|2,13 18,13|12,14 18,18',
 '拍':'1,6 8,6|5,1 5,17 3,18|1,13 8,10|13,1 11,5|9,18 9,5 17,5 17,18|9,11 17,11|9,17 17,17',
 '轮':'1,5 8,5|5,1 2,11 8,11|6,8 6,18|1,15 8,13|8,9 11,6 13,2 16,6 19,8|11,8 11,16 12,17 17,17 18,14|11,13 17,9',
 '廓':'9,1 10,3|18,4 3,4 3,13 1,18|5,6 11,6 11,9 5,9 5,6|5,11 11,11 8,13 8,18 6,18|4,15 12,14|14,18 14,6 18,6 16,10 18,13 18,15 16,16',
 '上':'9,2 9,17|10,8 17,8|2,17 18,17',
 '本':'2,6 18,6|10,1 10,18|10,6 6,12 2,15|10,6 14,12 18,15|6,14 14,14',
 '删':'1,18 2,14 2,3 6,3 6,17 5,18|7,18 8,14 8,3 12,3 12,17 11,18|1,10 13,10|15,4 15,14|18,1 18,17 16,18',
 '证':'2,2 5,5|1,8 4,8 4,17 7,14|7,3 18,3|13,3 13,17|14,9 18,9|9,8 9,17|6,17 19,17',
 '据':'1,6 7,6|4,1 4,17 2,18|1,13 7,10|6,18 9,12 9,2 18,2 18,6 9,6|9,10 19,10|14,7 14,13|10,18 10,13 18,13 18,18|10,17 18,17',
 '不':'2,3 18,3|12,3 8,9 2,13|10,7 10,18|13,8 18,13',
 '足':'4,2 16,2 16,8 4,8 4,2|10,8 10,16|11,12 17,12|5,10 4,15 2,18|5,13 9,16 13,17 19,17'}
def text(im,x,y,label,color=INK,size=16):
    d=ImageDraw.Draw(im)
    for run in re.findall('[ -~]+|[^ -~]',label):
        if run.isascii():
            f=font(size)
            d.text((x,y),run,fill=color,font=f,anchor='lm')
            x+=int(math.ceil(f.getlength(run)))
        else:
            q=6;w=(size+2)*q
            m=Image.new('L',(w,w));p=ImageDraw.Draw(m)
            for stroke in GLYPH[run].split('|'):
                pts=[tuple(round(int(v)*(w-1)/20) for v in pt.split(',')) for pt in stroke.split()]
                p.line(pts,255,round(.082*w),joint='curve')
            m=m.resize((size+2,size+2),Image.Resampling.LANCZOS)
            im.paste(color,(x,y-(size+2)//2,x+size+2,y-(size+2)//2+size+2),m)
            x+=size+2
    return x
def verified_new(scene,plan):
    # The current renderer also uses an F10 subfolder. Its parent and proof
    # MUST be from this experiment, never from the baseline tree.
    root=J/'F10'
    assert root.resolve()==root and root!=e.WORK/'F10'
    stop=read(J/'STOP_AT_10000.json');ready=read(J/'READY_FOR_CPU.json')
    fit=Path(stop['fit'])
    assert fit.resolve()==fit and fit.is_relative_to(J)
    proof=read(fit/'F10.json')
    manifest=read(root/'manifest.json');deleted=read(J/'delete_10k.json')
    assert ready['proof']==sha(fit/'F10.json') and proof['manifest']==sha(root/'manifest.json')
    assert manifest['status']==proof['status']=='PASS' and not proof['smoke']
    assert proof['step']==ready['step']==stop['step']==manifest['step']==deleted['step']==10000
    ck=stop['checkpoint']
    assert re.fullmatch('[a-f0-9]{64}',ck) and ck==ready['checkpoint']==proof['checkpoint']==manifest['checkpoint']==deleted['checkpoint']
    assert Path(manifest['checkpoint_path']).resolve()==(fit/'10000/complete_010000.pt').resolve()
    assert proof['updates']==manifest['optimizer_updates']==deleted['updates']==0
    assert proof['views']==manifest['views']==manifest['training_views']==597 and manifest['resolution']==[960,640]
    assert manifest['training_split']=='all_597' and manifest['physical'] is True
    assert manifest['views_sha']==sha(J/'runtime/views.json') and manifest['code']==sha(HERE/'render_new.py')
    e.validate_rows(manifest,e.ALL,scene)
    assert deleted['code']==sha(HERE/'deletion_check.py') and deleted['plan']==sha(PLAN)
    lookup={r['actor']:r for r in deleted['rows']}
    assert len(lookup)==len(deleted['rows'])==len(plan['items'])==16 and set(lookup)=={r['actor'] for r in plan['items']}
    for item in plan['items']:
        r=lookup[item['actor']]
        assert all(r.get(k)==v for k,v in item.items()) and r['owner_channel_zero'] is True
        assert 0<=r['rgb_replay_error']<.01
        assert r['source']==manifest['files'][e.filename((item['raw'],item['camera']))]['native']
    return root,manifest['files'],lookup,dict(checkpoint=ck,source_manifest=proof['manifest'],
        deletion=sha(J/'delete_10k.json'),proof=ready['proof'],deletion_script=deleted['code'])
def panel(columns,mask,a,i,c,n,core):
    assert len(columns) in (3,4,5) and all(v.shape==mask.shape+(3,) and v.dtype==np.uint8 for v in columns)
    assert mask.dtype==bool and mask.any()
    h,w=mask.shape
    # A single common pixel transform per contact sheet. Pixel duplication
    # for small objects; area sampling only for very wide views.
    k=2 if w<170 else 1
    if max(w,h)>360:k=360/max(w,h)
    sw,sh=round(w*k),round(h*k)
    def resize(arr):
        if k==1:return arr.copy()
        return cv2.resize(arr,(sw,sh),interpolation=cv2.INTER_NEAREST if k>1 else cv2.INTER_AREA)
    tiles=list(map(resize,columns))
    assert np.array_equal(tiles[0],tiles[1])
    surface=resize(mask.astype('B')) if k>=1 else cv2.resize(mask.astype('f'),(sw,sh),interpolation=cv2.INTER_AREA)>.3
    surface=surface.astype('B')
    kernel=np.ones((3,3),'B')
    edge=cv2.morphologyEx(surface,cv2.MORPH_GRADIENT,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    assert edge.any()
    tiles[1][cv2.dilate(edge.astype('B'),kernel)>0]=[7,32,37]
    tiles[1][edge]=[91,250,218]
    gap,pad=5,12
    width=2*pad+(sw+gap)*len(tiles)-gap
    im=Image.new('RGB',(width,sh+91),'#0e1621');d=ImageDraw.Draw(im)
    d.rounded_rectangle((pad,10,pad+53,36),6,fill='#163e3e')
    d.text((pad+27,23),'a'+str(a),font=font(17),fill=ACCENT,anchor='mm')
    x=text(im,pad+65,23,'065   /   raw %03d   /   %s'%(i,c.removeprefix('CAM_')),INK,15)
    if a==18:x=text(im,x+16,23,'证据不足',WARN,15)
    meta=f'ID {n:,} px    CORE {core:,} px'
    f=font(13,False)
    assert width-pad-f.getlength(meta)>x+6
    d.text((width-pad,23),meta,font=f,fill=MUTED,anchor='rm')
    labels=['实拍','身份轮廓','上轮  F10','本轮  I10',f'I10  删 a{a}']
    for idx,tile in enumerate(tiles):
        x=pad+(sw+gap)*idx
        d.rectangle((x,47,x+sw-1,sh+78),fill=('#152c31' if idx==3 else '#1a2736'))
        end=text(im,x+10,62,labels[idx],ACCENT if idx in (1,3) else WARN if idx==4 else INK,15)
        assert end<x+sw
        im.paste(Image.fromarray(tile),(x,79))
    buf=io.BytesIO();im.save(buf,format='WEBP',lossless=True,quality=100,method=5)
    encoded=buf.getvalue()
    with Image.open(io.BytesIO(encoded)) as back:
        assert back.format=='WEBP' and back.mode=='RGB' and np.array_equal(np.asarray(back),np.asarray(im))
    return encoded,dict(size=list(im.size),tile_size=[sw,sh],tiles_xyxy=[[pad+(sw+gap)*j,79,pad+(sw+gap)*j+sw,79+sh] for j in range(len(tiles))],
        resize='area' if k<1 else 'nearest_2x' if k>1 else 'native')

def pinned_rgb(root,files,key):
    file=e.filename(key)
    row=files[file]
    path=root/file
    assert path.resolve()==path and Path(row['native_path'])==path
    return e.image(path,row['native'],pixels=row['rgb'])
def once(path,data,verify):
    assert path.resolve()==path and path.parent==OUT
    if not verify and not path.exists():
        with tempfile.NamedTemporaryFile(dir=OUT) as tmp:
            tmp.write(data);tmp.flush();os.fsync(tmp.fileno())
            os.link(tmp.name,path)
    assert path.read_bytes()==data,('unexpected or changed output',path)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    flags=ap.add_mutually_exclusive_group(required=True)
    for k in ['dry-run','write','verify']:flags.add_argument('--'+k,action='store_true')
    args=ap.parse_args()
    dry=args.dry_run
    assert OUT.resolve()==OUT
    print('RESOURCE',sp.resources(),flush=True)
    assert sha(PLAN)=='21cdcfc6f0d5dc935550f5aa6efa45c14799364b267811f0d50f0646a5d37edf'
    scene=sp.check_inputs()
    plan=dc.choose()
    assert read(PLAN)==plan and plan['mask']==sp.MASKS and len(plan['items'])==16
    baseline,old,proof,_=sp.source('F10',scene)
    assert baseline==e.WORK/'F10' and proof['step']==10000
    fit_scores=J/'score/F10.json'
    assert sha(fit_scores)=='45ca0ccce11df5830b9cb08bc5a0a29e8d09f364791ebd888292d10558462fb2'
    previous=read(fit_scores)
    assert previous['status']=='PASS' and previous['mask_manifest']==sp.MASKS and previous['model']=='F10'
    assert previous['evidence']==proof and previous['script']==sha(sp.SRC)
    scored={(u['actor'],u['raw'],u['camera']):u for u in previous['objects']}
    if not dry:
        current,new,probes,current_proof=verified_new(scene,plan)
        assert current!=baseline and current_proof['checkpoint']!=proof['checkpoint']
    # Extras are disjoint from selected deletion tests. They never have a fifth column.
    jobs=[(v,True,'') for v in plan['items']]
    for actor,i,k,reason in EXTRA:
        jobs.append((dict(actor=actor,code=actor+1,raw=i,camera=e.CAMS[k],key=f'{i:03}_{k}.npz'),False,reason))
    assert len({(r['actor'],r['raw'],r['camera']) for r,_,_ in jobs})==len(jobs)
    payloads={};rows=[]
    for record,probe,note in jobs:
        sp.resources()
        a=record['actor'];tag=f'a{a}'
        i=record['raw'];c=record['camera'];key=(i,c)
        assert scene['index'][key]['file']==record['key'] and record['code']==a+1
        (row,cut,mask,core),=[d for d in sp.regions(scene,key) if d[0]['actor']==tag]
        assert all(scored[tag,i,c][k]==v for k,v in row.items())
        n,b=row['pixels_480'],row['core_480']
        if probe:
            assert n==record['pixel_count'] and b==record['core'] and core is not None
            assert (a==18)==(n<128)
        ref=e.gt_at(scene,key)
        base=pinned_rgb(baseline,old,key)
        columns=[ref[cut],ref[cut],base[cut]]
        source=dict(gt_rgb=digest(ref.tobytes()),F10=old[e.filename(key)]['native'],mask=scene['index'][key]['sha256'])
        deletion=None
        if not dry:
            latest=pinned_rgb(current,new,key)
            source['I10']=new[e.filename(key)]['native']
            columns.append(latest[cut])
            if probe:
                trial=probes[a]
                png=J/'delete_10k'/f'{tag}.png'
                assert png.resolve()==png and trial['source']==source['I10']
                gone=e.image(png,trial['deleted'])
                columns.append(gone[cut])
                source['I10_deleted']=trial['deleted']
                d=np.abs(latest[cut].astype('f')-gone[cut]).mean(2)
                # Deletion used an independent cold replay before removing the actor.
                # Compare local changes to within its measured <= 2 u8 maximum drift.
                stats={'body_change':float(d[mask].mean()),'core_change':float(d[core].mean())}
                assert all(abs(trial[k]-u)<=2.00001 for k,u in stats.items())
                deletion={k:trial[k] for k in ['core_own','remaining_alpha','core_change','body_change',
                         'companion_change','distant_change','owner_channel_zero','rgb_replay_error']}
        raw,layout=panel(columns,mask,a,i,c,n,b)
        fname=tag+'.webp' if probe else f'{tag}_{i:03}_{e.CAMS.index(c)}.webp'
        assert fname not in payloads
        payloads[fname]=raw
        if a==18:note='证据不足。仅末帧正前可见，身份像素少于 128，不计入 15 车主比较。'
        rows.append(dict(**row,code=a+1,index=e.CAMS.index(c),file=fname,sha256=digest(raw),bytes=len(raw),
            kind='deletion' if probe else 'additional',columns=COLUMNS[:len(columns)],layout=layout,hashes=source,
            deletion=deletion,note=note,main_eligible=n>=128))
    assert len(payloads)==len(jobs) and sum(r['kind']=='deletion' for r in rows)==16
    total=sum(map(len,payloads.values()))
    print('PANEL_CHECK',len(rows),'bytes',total,'max',max(map(len,payloads.values())),sp.resources(),flush=True)
    if dry:
        assert all(r['columns']==COLUMNS[:3] and r['deletion'] is None for r in rows)
        assert all(len(r['layout']['tiles_xyxy'])==3 for r in rows)
        print('DRY_RUN_PASS 16 planned, %d additional. GT, outline and F10 only. No output files.'%len(EXTRA))
        return
    assert all((r['deletion'] is not None)==(r['kind']=='deletion') for r in rows)
    assert all(len(r['columns'])==(5 if r['kind']=='deletion' else 4) for r in rows)
    assert sha(baseline/'manifest.json')==proof['source_manifest'] and sha(current/'manifest.json')==current_proof['source_manifest']
    assert sha(J/'delete_10k.json')==current_proof['deletion'] and sha(sp.MASK/'manifest.json')==plan['mask']
    manifest=dict(schema='hyporender.contact-review.v1',scene='065',step=10000,format='WebP lossless RGB',script=sha(SRC),
        plan=sha(PLAN),selection=plan['selection'],mask=plan['mask'],grid=[960,640],mask_grid=[480,320],
        bbox='xyxy right/bottom exclusive. Same crop and transform in every column.',
        labels=dict(zip(COLUMNS,LABELS)),bindings={'F10':dict(checkpoint=proof['checkpoint'],source_manifest=proof['source_manifest'],
        score=sha(fit_scores)),'I10':current_proof,'scorer':sha(sp.SRC)},rows=rows,
        counts=dict(planned=16,additional=len(EXTRA),bytes=total))
    blob=(json.dumps(manifest,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    sp.resources()
    if args.write:OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT and OUT.is_dir()
    # The manifest is published last. An interrupted run can be resumed exactly.
    for fn,data in payloads.items():once(OUT/fn,data,args.verify)
    assert {f.name for f in OUT.glob('*.webp')}==set(payloads)
    once(OUT/'manifest.json',blob,args.verify)
    print('PASS',OUT/'manifest.json',digest(blob),sp.resources(),flush=True)
if __name__=='__main__':main()
