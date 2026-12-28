"""Generate a standalone report with a local switch for the curated crop comparisons."""
import json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
def val(name):return json.loads((D/(name+'.json')).read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def selection(x,cols):return {k:x[k] for k in cols}
def extract(data):
    return {actor:selection(t,['n','above5','belowHalf','belowCut','sigma_cm','alpha']) for actor,t in data.items()}
def main():
    full=(D/'quality.json').is_file() and (D/'score/records/P05.json').is_file()
    branches=['A','P05','Z25','Omni'] if full else ['A','Z25','Omni']
    q=val('quality' if full else 'quality_control')
    assert q['order']==branches
    ctrl=val('quality_control')
    if full:
        assert [(r['key'],r['xyxy'],r['n']) for r in q['rows']]==[(r['key'],r['xyxy'],r['n']) for r in ctrl['rows']]
        for x,y in zip(q['rows'],ctrl['rows']):
            for k in ('crop_lpips','mae','psnr','edge','ssim','detail'):
                assert all((a==b) or abs(a-b)<.00002 for a,b in zip([x[k][0],*x[k][2:]],y[k]))
    for k in sorted({r['actor']+r['camera'] for r in q['rows']}):
        if k in q['summary']:continue
        views=[r for r in q['rows'] if r['actor']+r['camera']==k]
        ag={'n':len(views)}
        for m in ['crop_lpips','psnr','ssim','mae','core','edge','ring','detail']:
            measurements=[v[m] for v in views if None not in v[m]]
            if measurements:
                ag[m]=dict(n=len(measurements),means=[round(math.fsum(t)/len(t),6) for t in zip(*measurements)])
        q['summary'][k]=ag
    scores={}
    known=['A','P05'] if full else ['A']
    for name in known:
        row=val('score/records/'+name)
        assert row['checkpoint']==val('contribution_'+name)['checkpoint']
        scores[name]=dict(photo=row['photo']['all'],main=selection(row['groups']['all'],['n','good','success','le2','covered','residual','mae']),
              good={k:t['good'] for k,t in row['groups'].items()},road=row['road']['visible'],deleted=row['road']['deleted']['new'])
    seed=val('seed_lineage')['actors']
    fields=['init','world_cm','canonical_cm','world_same_actor_cm','world_over_2x_local','born','split_marker','original','survivors','max_family']
    rows={a:selection(v,fields) for a,v in seed.items()}
    stages={n:extract(val('track_'+str(n))['actors']) for n in (2000,5000,10000,15000,20000,25000)}
    tracks={'A':stages[5000],'Omni':extract(val('track_omni')['actors']),'Z25':stages[25000]}
    if full:tracks['P05']=extract(val('track_P05')['actors'])
    proof={name:val('footprint_'+name)['actors'] for name in branches}
    mass={name:val('contribution_'+name)['actors'] for name in branches if name!='Omni'}
    origin={name:val('family_'+name)['actors'] for name in mass}
    screen={name:val('screen_'+name)['actors'] for name in known if (D/('screen_'+name+'.json')).is_file()}
    status=val('decision') if (D/'decision.json').is_file() else {'title':'车辆高斯为何越训越大','summary':'先看车辆贡献和初始化尺度，再检验单变量分裂。'}
    examples=[]
    if full:
        index={r['key']:r for r in q['rows']}
        for e in q['examples']:
            r=index[e['key']];p=D/'figures'/e['file']
            if p.is_file():assert digest(p)==e['sha']
            examples.append(dict(key=e['key'],file=e['file'],mae=r['mae'],lp=r['crop_lpips'],size=r['xyxy']))
        assert examples
        assert [v['key'] for v in val('plates')['examples']]==[x['key'] for x in examples]
        for e in val('plates')['examples']:
            p=D/'figures'/e['file']
            if p.is_file():assert digest(p)==e['sha']
        assert val('paired')['quality']==digest(D/'quality.json')
        for k in known:
            assert val('screen_'+k)['checkpoint']==val('score/records/'+k)['checkpoint']
            assert val('family_'+k)['checkpoint']==val('score/records/'+k)['checkpoint']
    obj=dict(branches=branches,full=full,summary=q['summary'],scores=scores,stage=stages,track=tracks,seed=rows,foot=proof,
         support=val('support')['training']['all'],mass=mass,origin=origin,screen=screen,
         life=val('lifetimes')['actors'],early=val('early')['records'],blob=val('blob_origin'),matte=val('matte')['summary'],paired=val('paired')['groups'] if full else {},verdict=status,examples=examples)
    if full:
        t=val('records/P05')
        obj['events']=t['timeline']
        obj['trialseed']={a:selection(v,fields) for a,v in val('seed_P05')['actors'].items()}
    st=val('stages')
    geo=val('stage_geometry')
    assert st['anchors']==digest(D/'quality.json') and len(st['records'])==377
    assert [r['key'] for r in st['records']]==[r['key'] for r in q['rows']]
    assert geo['groups']['all']['good'][0]==scores['A']['main']['good']
    for e in st['examples']:
        p=D/'figures'/e['file']
        if p.is_file():assert digest(p)==e['sha']
    obj['history']=dict(stage=st['summary'],examples=st['examples'],geom=geo['groups'],rows=geo['rows'])
    text=(D/'page.html').read_text(encoding='utf-8').replace('/*DATA*/',json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    assert '/*DATA*/' not in text and '{{' not in text
    (D/'index.html').write_text(text,encoding='utf-8',newline='\n')
    print(full,len(examples),digest(D/'index.html'))
if __name__=='__main__':main()
