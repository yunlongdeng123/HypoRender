"""CPU-only alternative with widened rejection of static edge contamination.
Run on the progressive path with CUDA_VISIBLE_DEVICES= and a single CPU thread:
python -B full_pole_clean_eval.py four   # followed by clip and full
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

import full_pole_eval as previous
import full_pole_clean as g
from full_pole_eval import (HERE,CASES,CAM,STAGES,FIT_SHA,MODEL,NATIVE,inputs,read,sha,
                            pixel,require,processed,png,metrics,a,delta,digest,summarize,
                            movie,save)

OUT=HERE/'full_pole02'
CODE={**previous.CODE,**{p.name:sha(p) for p in (Path(__file__),Path(g.__file__),Path(previous.__file__))}}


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
                     postprocessing='Single-exposure clean pole constraint on formal joined ReCam, same-clock 35K and Qwen only',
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
