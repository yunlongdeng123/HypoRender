"""Replay D15 and H15 at native 960 without rendering. CPU only.
Run with hyporender-cpu/bin/python -B audit.py. All sampled arrays stay on the server.
"""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 's1_d_hires_20261227'
sys.path.insert(0, str(SRC))
import depth_score as d

def collect():
    prior = d.data(d.REC/'depth_score.json')
    assert prior['source']==d.digest(d.__file__) and prior['check']==d.digest(d.CHECK)
    maps=d.grids(d.load_meta())
    fields={dom:{} for dom in ['native','raster','visible','delete','median3']}
    for key,images,receipt,hashes in d.load_fields(False):
        for domain in fields:
            q=maps[key]['raster' if domain=='raster' else 'native']
            x,y=q['x'],q['y']
            zname,aname=d.LAYERS[domain if domain in ('visible','delete') else 'static']
            def sample(img):
                if domain!='median3':return img[y,x]
                return np.median([img[y+j,x+k] for j in [-1,0,1] for k in [-1,0,1]],axis=0)
            alpha=np.stack([sample(im[aname]) for im in images],1)
            delta=np.stack([sample(im[zname]) for im in images],1)-q['z'][:,None]
            fields[domain][key]=dict(q,a=alpha,dz=delta)
    assert prior['checkpoints']==receipt and prior['files']==hashes
    for dm,label,layer in [('native','primary','static'),('raster','sensitivity','static'),('visible','primary','visible'),('delete','primary','delete')]:
        assert d.summarize(fields[dm],dm=='native')==prior[label][layer]
    return fields

def pairs(rows):
    result=[]
    for raw in d.FOUR:
        f,r=rows[raw,1],rows[raw,3]
        ids,fi,ri=np.intersect1d(f['beam'],r['beam'],assume_unique=True,return_indices=True)
        for beam,i,j in zip(ids,fi,ri):
            row={'raw':raw,'beam':int(beam)}
            for key,q,idx in (('front',f,i),('right',r,j)):
                gt=float(q['z'][idx])
                tolerance=.15+.025*gt
                point={'xy':[int(q[axis][idx]) for axis in ['x','y']],'gt':gt,'tolerance':tolerance}
                for label,e,a in zip(d.METHODS,q['dz'][idx],q['a'][idx]):
                    point[label]={'z':float(e+gt),'alpha':float(a),'dz':float(e),'excess':float(abs(e)-tolerance),
                                  'state':'weak' if a<.5 else 'far' if e>tolerance else 'near' if e<-tolerance else 'pass'}
                row[key]=point
            a,b=[all(row[c][m]['state']=='pass' for c in ('front','right')) for m in d.METHODS]
            row['state']=('retained' if b else 'lost') if a else ('gained' if b else 'both_failed')
            result.append(row)
    return result

CAMS=('front','right')
def counts(rows):
    return {k:sum(r['state']==k for r in rows) for k in ('retained','lost','gained','both_failed')}

def paired_stats(rows):
    valid=[r for r in rows if all(r[c][m]['alpha']>=.5 for m in d.METHODS for c in CAMS)]
    res=dict(n=len(rows),joint=len(valid),changes=counts(rows))
    for c in CAMS:
        dz=np.array([[r[c][m]['dz'] for m in d.METHODS] for r in valid])
        res[c]={'signed_m':dz.mean(0).tolist(),'mae_m':np.abs(dz).mean(0).tolist(),
                'h_farther':int(np.sum(dz[:,1]>dz[:,0]))}
    return res

def failures(rows,m):
    sign=lambda r: '+'.join(c+'_'+r[c][m]['state'] for c in CAMS if r[c][m]['state']!='pass')
    alpha=[r[c][m]['alpha'] for r in rows for c in CAMS]
    covered=[r for r in rows if all(r[c][m]['alpha']>=.5 for c in CAMS)]
    excess=np.array([max(r[c][m]['excess'] for c in CAMS) for r in covered])
    assert len(excess) and (excess>0).all()
    return dict(n=len(rows),types=dict(Counter(sign(r) for r in rows)),
                alpha_min=min(alpha),covered=len(covered),
                max_excess_m_quantiles_0_25_50_75_100=np.quantile(excess,[0,.25,.5,.75,1]).tolist(),
                excess_le_cm={cm:int((excess<=cm/100).sum()) for cm in (1,2,5,10)})

def depth_bins(rows):
    return {tier:paired_stats(group) for tier,group in [
        ('under20',[r for r in rows if r['front']['gt']<20]),
        ('20to30',[r for r in rows if 20<=r['front']['gt']<30]),
        ('30plus',[r for r in rows if r['front']['gt']>=30])] if group}

def main():
    data={k:pairs(p) for k,p in collect().items()}
    primary=data['native']
    assert counts(primary)=={'retained':681,'lost':18,'gained':9,'both_failed':182}
    assert len({(r['raw'],r['beam']) for r in primary})==890
    for k in data:
        assert [(r['raw'],r['beam']) for r in data[k]]==[(r['raw'],r['beam']) for r in primary]
    summary=dict(replay='PASS',source=d.digest(__file__),score_code=d.digest(d.__file__),
        score_record=d.digest(d.REC/'depth_score.json'),order=list(d.METHODS),
        camera_grid_px=[960,640],methods=dict(native='Nearest unwarped CP pixel, static layer.',
            raster='Alternate rasterizer pixel-center convention, static layer.',
            visible='Primary CP pixel, aggregate with actors.',
            delete='Primary CP pixel, aggregate with a3 removed on originally visible road.',
            median3='Pixelwise 3x3 medians of depth and alpha separately at primary static pixel. Diagnostic only.'),
        protocol=['890 pairs of (raw, beam) under the original road conflict masks.',
                  'Both cameras require alpha >= 0.5 and abs(dz) <= 0.15 + 0.025*gt.',
                  'Optical z in meters. dz = estimate - gt. excess = abs(dz) - tolerance.',
                  'Threshold summary is the larger positive excess of a pair, for covered beams only.',
                  'Coordinates are zero-based, x then y. Depth bins use measured front optical Z.',
                  'Means are paired over joint coverage across both cameras and both checkpoints.'],
        all=paired_stats(primary),by_frame={},depth_bins=depth_bins(primary),
        by_definition={k:counts(v) for k,v in data.items()})
    for i in d.FOUR:
        subset=[r for r in primary if r['raw']==i]
        summary['by_frame'][i]=dict(all=paired_stats(subset),depth_bins=depth_bins(subset))
    for group,method in [('lost','H15'),('gained','D15'),('both_failed','H15')]:
        rows=[r for r in primary if r['state']==group]
        summary[group]=failures(rows,method)
        summary[group]['reclassification']={k:counts([v for r,v in zip(primary,items) if r['state']==group])
            for k,items in data.items() if k!='native'}
        summary[group]['directions_by_frame']={i:failures(sub,method)['types'] for i in d.FOUR
            if (sub:=[r for r in rows if r['raw']==i])}
    changes=[]
    for j,record in enumerate(primary):
        if record['state'] not in ('lost','gained'):continue
        record=dict(record)
        record['same_beam_states']={k:o[j]['state'] for k,o in data.items() if k!='native'}
        changes.append(record)
    summary['changes']=changes
    d.write(HERE/'road_960.json',summary)
    print('MATCH',summary['all'],summary['by_definition'])
    print('LOST',summary['lost'])
    print('GAINED',summary['gained'])
    print('BOTH_FAILED',summary['both_failed'])
    print('BINS069',summary['by_frame'][69]['depth_bins'])

if __name__=='__main__':
    main()

