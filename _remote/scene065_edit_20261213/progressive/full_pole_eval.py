"""Single-exposure CPU pole registration study. Run four, clip, then full.
No GPU, real-photo input, window blending or changes to the accepted streams.
"""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from tri_audit import processed,read,sha,png,require,MODEL,NATIVE,digest
import lateral_assess as a
import full_pole_geometry as g

HERE=Path(__file__).resolve().parent
OUT=HERE/'full_pole01'
FIT_SHA='1254defad4463af464ff969a3eb6f4f73043c18fcca5ecb412ec1ce9af003efc'
CAM='front_left'
CASES=('right025','right10')
STAGES={'four':[39,58,77,145],'clip':range(48,65),'full':range(199)}
FFMPEG=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2')
CODE={p.name:sha(p) for p in (Path(__file__),Path(g.__file__),Path(a.__file__))}
cv2.setNumThreads(1)


def inputs(case):
    root=HERE/f'full_{case}_01'
    dpath=root/'native'/case/CAM/'complete.json'
    cpath=root/'tri'/CAM/'conditions.json'
    spath=root/'source'/case/CAM/'complete.json'
    mpath=root/'tri'/CAM/'stream.json'
    rpath=root/'outputs'/case/(CAM+'.json')
    d=read(dpath,read(root/'complete.json')['receipts'][CAM])
    c=read(cpath)
    s=read(spath,read(root/'turbo/full.json')['cameras'][CAM]['sha256'])
    m=read(mpath)
    r=read(rpath,m['joined_sha256'])
    require(all(x['verified'] and x['case']==case and x['camera']==CAM and
                x['checkpoint']==MODEL for x in [d,c,s,m]),'camera, status or model')
    dh,sh=sha(dpath),sha(spath)
    require(c['native']==dh and m['formal_steps']==100 and m['first_of_second']==99
            and [w['start'] for w in m['windows']]==[0,78],'inputs')
    require(all(len(x)==199 for x in [d['rows'],c['frames'],s['rows'],r['rows']]),'count')
    proof={}
    for w in m['windows']:
        p=read(w['pair'],w['pair_sha256'])
        q=read(w['path'],w['receipt_sha256'])
        require(p['source_sha256']==sh and p['native_sha256']==dh and
                p['camera']==CAM and p['case']==case and p['checkpoint_sha256']==MODEL
                and q['finite_model_outputs']==50 and q['status']=='DYNAMIC_RECAM_WINDOW_COMPLETE'
                and q['identity']['pair_sha256']==w['pair_sha256'] and
                len(p['rows'])==len(q['frames'])==121,'window proof')
        for j,(pair,frame) in enumerate(zip(p['rows'],q['frames'])):
            i=w['start']+j
            require(pair['camera']==CAM and pair['raw']==d['rows'][i]['raw']==s['rows'][i]['raw']==r['rows'][i]['raw']==i
                    and pair['timestamp_us']==d['rows'][i]['timestamp_us']
                    and pair['step']==frame['step']==j and pair['timestamp_s']==i/10
                    and pair['key']==frame['key']==f'raw{i:03d}' and
                    pair['condition']==c['frames'][i] and pair['source']==s['rows'][i]['source'],'pair')
            if (i<99)==(w['start']==0):
                require(all(frame[k]==r['rows'][i][k] for k in ['path','sha256']),'joined')
                proof[i]=frame
    hashes=dict(native=dh,source=sh,condition=sha(cpath),stream=sha(mpath),joined=sha(rpath))
    return dpath.parent,d['rows'],c['frames'],s['rows'],proof,hashes


def pixel(ref):
    im=png(ref['path'],ref['sha256'])
    require(digest(im.tobytes())==ref['rgb_sha256'],'RGB digest')
    return im


def metrics(rgb,geo):
    centre=int(round(geo[0][240]))
    padded=np.pad(rgb,((0,0),(84,84),(0,0)),mode='edge')
    x,w=a.tracks(padded,centre+84)
    x=x-84
    fields=['x_px','width_px','p95_px','step_px','step_y','kink_px','kink_y','gap_px','coverage']
    def summary(t):
        m=a.morphology(t)
        return {k:m[k] for k in fields}
    stats=summary((x,w))
    support=geo[2][a.Y]>-1.74
    physical=summary(tuple(np.where(support,v,np.nan) for v in (x,w)))
    for k in ('step_px','kink_px','p95_px'):
        stats['shaft_'+k]=physical[k]
    trace=g.measure(rgb,geo,True)
    if trace is None:
        return stats,None
    cx,ww,_=trace
    shaft=g.sample(rgb,cx[:,None]+ww[:,None]*np.linspace(-.25,.25,5))
    # Compare texture at a common 2m physical interval, in 100 equal rows.
    y=np.rint(np.interp(np.linspace(-1.,1.,100),geo[2][::-1],g.Y[::-1])).astype(int)
    return stats,shaft[y].astype('f')


def delta(a,b):
    return round(float(cv2.absdiff(a,b).mean()),5)


def summarize(rows):
    changed=[r for r in rows if r['changed']]
    res={'changes':[r['raw'] for r in changed],
         'reason':dict(Counter(r['reason'] for r in rows)),
         'exterior_spill':sum(r['exterior_spill'] for r in rows),
         'owner_spill':sum(r['owner_spill'] for r in rows),
         'max_changed_fraction':round(max(r['changed'] for r in rows)/(480*832),6)}
    for k in ['before','after']:
        def avg(vals):
            vals=[v for v in vals if v is not None]
            return round(float(np.mean(vals)),5) if vals else None
        info={}
        for name in ['x_error_px','width_error_px','step_px','kink_px','p95_px','shaft_step_px','shaft_kink_px',
                     'coverage','motion_error_px','width_motion_error_px','shaft_temporal_mae']:
            info[name]=avg([r[k].get(name) for r in changed])
        info['whole_temporal_mae']=avg([r.get(k+'_temporal_mae') for r in rows])
        res[k]=info
    res['shaft_transitions']=sum('motion_error_px' in r['after'] for r in changed)
    return res


def frame(base,i,d,c,s,f,fit,folder,previous):
    generated=pixel(f)
    result=generated
    record=dict(raw=i,path=f['path'],sha256=f['sha256'],original_sha256=f['sha256'],
                timestamp_us=d['timestamp_us'],camera_timestamp_s=d['camera_timestamp_s'],
                source_sha256=s['source']['sha256'],condition_sha256=c['sha256'],
                owner_sha256=d['files']['owner.png'],reason='same_pose',
                changed=0,owner_spill=0,exterior_spill=0)
    adjacent=previous and previous[0]+1==i
    scores={}
    if not s['same_pose']:
        require(s['prediction'] is not None,'Missing Qwen')
        native=pixel(c)
        source=pixel(s['source'])
        framebase=base/f'raw{i:03d}'
        owner=processed(png(framebase/'owner.png',d['files']['owner.png'],True,NATIVE),True)
        require(np.array_equal(native,processed(png(framebase/'native.png',d['files']['native.png'],size=NATIVE))),'35K')
        geo=g.project(d,fit)
        result,detail=g.correct(geo,native,source,generated,owner)
        record.update(detail)
        require(np.array_equal(result[owner!=0],generated[owner!=0]),'actor overlap')
        if detail['changed']:
            path=folder/'frames'/f'raw{i:03d}.png'
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as output:
                    Image.fromarray(result).save(output,'PNG')
            h=sha(path)
            require(np.array_equal(png(path,h),result),'changed result differs from probe')
            record.update(path=str(path),sha256=h)
            for tag,img in zip(['native','qwen','before','after'],[native,source,generated,result]):
                m,band=metrics(img,geo)
                record[tag]=m
                scores[tag]=m,band
                if tag=='native':
                    continue
                for k in ['x','width']:
                    key=k+'_px'
                    if None in (m[key],record['native'][key]):
                        continue
                    err=m[key]-record['native'][key]
                    m[k+'_error_px']=round(abs(err),5)
                    if adjacent and previous[3]:
                        p=previous[3]
                        if None not in (p[tag][0][key],p['native'][0][key]):
                            val=err-(p[tag][0][key]-p['native'][0][key])
                            m[('' if k=='x' else 'width_')+'motion_error_px']=round(abs(val),5)
                if adjacent and previous[3] and band is not None and previous[3][tag][1] is not None:
                    m['shaft_temporal_mae']=delta(band,previous[3][tag][1])
            # Reproduce the earlier detector as a separate audit. This ROI is
            # never passed to the registration or its decision to skip a frame.
            if i in a.ROI:
                x0=max(65,a.ROI[i]+(-61 if base.parent.name=='right10' else -10))
                record['legacy']={}
                for tag,img in [('native',native),('before',generated),('after',result)]:
                    m=a.morphology(a.tracks(img,x0))
                    record['legacy'][tag]={k:m[k] for k in ['x_px','width_px','step_px','kink_px','coverage']}
    if adjacent:
        record['before_temporal_mae']=delta(generated,previous[1])
        record['after_temporal_mae']=delta(result,previous[2])
    record['rgb_sha256']=digest(result.tobytes())
    return record,(i,generated,result,scores)


def movie(path,rows):
    require(len(rows)==199 and all(r['raw']==i for i,r in enumerate(rows)),'timeline')
    if not path.exists():
        tmp=path.with_suffix('.part.mp4')
        cmd=[str(FFMPEG),'-v','error','-nostdin','-n','-filter_threads','1','-f','rawvideo','-pix_fmt',
             'rgb24','-s','832x480','-r','10','-i','pipe:0','-c:v','libx264','-threads','2',
             '-preset','fast','-pix_fmt','yuv420p','-crf','15','-movflags','+faststart',str(tmp)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            for row in rows:
                enc.stdin.write(pixel(row).tobytes())
            enc.stdin.close()
            require(enc.wait()==0,'encode')
        os.link(tmp,path)
        tmp.unlink()
    require(path.is_file(),'missing video')
    cmd=[str(FFMPEG),'-v','error','-nostdin','-xerror','-filter_threads','1','-threads','1','-i',
         str(path),'-f','rawvideo','-threads','1','-pix_fmt','rgb24','pipe:1']
    h=hashlib.sha256()
    errors=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as dec:
        for row in rows:
            block=dec.stdout.read(832*480*3)
            require(len(block)==832*480*3,'decode count or geometry')
            h.update(block)
            errors.append(delta(pixel(row),np.frombuffer(block,'uint8').reshape(480,832,3)))
        require(dec.stdout.read()==b'' and dec.wait()==0,'video trailing data')
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        require([cap.get(v) for v in [cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT]]==[832,480,10,199],'video metadata')
    finally:
        cap.release()
    return dict(path=str(path),sha256=sha(path),size=path.stat().st_size,decoded_rgb_sha256=h.hexdigest(),
                frames=len(rows),width=832,height=480,fps=10,mae=round(float(np.mean(errors)),5),
                max_frame_mae=max(errors),codec='H.264 yuv420p CRF15')


def save(path,payload):
    content=(json.dumps(payload,sort_keys=True,allow_nan=False,indent=1)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb') as f:
            f.write(content)
    require(sha(path)==digest(content),'existing record differs')


def run(case,stage):
    folder=OUT/case
    base,d,c,s,f,hashes=inputs(case)
    fit=read(HERE/'lateral_surface01/review.json',FIT_SHA)['pole']['fit']
    rows=[]
    prev=None
    for i in STAGES[stage]:
        record,prev=frame(base,i,d[i],c[i],s[i],f[i],fit,folder,prev)
        rows.append(record)
    probes={}
    for other in list(STAGES)[:list(STAGES).index(stage)]:
        p=folder/(other+'.json')
        check=read(p)
        require(check['inputs']==hashes and check['code']==CODE,'probe lineage')
        earlier={r['raw']:r['rgb_sha256'] for r in check['rows']}
        matches=[r['rgb_sha256']==earlier[r['raw']] for r in rows if r['raw'] in earlier]
        require(matches and all(matches),'probe disagreement')
        probes[other]=dict(sha256=sha(p),identical=len(matches))
    summary=summarize(rows)
    print(case,stage,json.dumps(summary),flush=True)
    mark=next(r for r in rows if r['raw']==58)
    print('058',json.dumps(mark.get('legacy')),flush=True)
    video=movie(folder/'front_left.mp4',rows) if stage=='full' else None
    report=folder/(stage+'.json')
    save(report,dict(case=case,camera=CAM,stage=stage,code=CODE,inputs=hashes,checkpoint=MODEL,
                     fit_sha256=FIT_SHA,rows=rows,metrics=summary,probes=probes,video=video,
                     postprocessing='Single-exposure pole constraint on formal joined ReCam, same-clock 35K and Qwen only',
                     scope='Measured on altered frames. Whole-frame temporal MAE includes all adjacent outputs. No shifted ground truth.'))
    return dict(metrics=summary,path=str(report),sha256=sha(report),video=video,probes=probes,
                raw058=dict(path=mark['path'],sha256=mark['sha256'],legacy=mark.get('legacy')))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=list(STAGES))
    stage=cli.parse_args().stage
    results={case:run(case,stage) for case in CASES}
    path=OUT/(stage+'.json')
    save(path,dict(results=results,stage=stage,code=CODE,checkpoint=MODEL,fit_sha256=FIT_SHA))
    print(path,sha(path))
