"""Package the offline three-camera viewer from measured diagnostics and original movies."""
import math, hashlib, json, sys, shutil
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
files=['front','left','right']
names=['正前','左前','右前']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def export(filename,obj,prefix=''):
    (D/filename).write_bytes((prefix+json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
def check(k):
    f=files[k]
    src=D/(f+'.json');path=D/(f+'-probe.json')
    a=read(src);b=read(path)
    mp=D/(f+'.mp4')
    assert a['code']==sha(H/'movies.py') and a['capture']==sha(H/'capture20.py')
    assert b['source']==sha(H/'probe.py') and b['parent']==sha(src)
    assert a['origin']=='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
    assert a['sha']==sha(mp) and a['size']==mp.stat().st_size
    rows=a.pop('rows');q=b['rows']
    assert len(rows)==len(q)==199
    for i,(r,p) in enumerate(zip(rows,q)):
        assert (r['i'],r['cam'])==(p['i'],p['cam'])==(i,k)
        assert p['near']['n']==r['rayHits'] and p['near']['n']+p['far']['n']==r['totalHits']
        assert p['near']['support']+p['far']['support']==r['covered']
        assert p['outside']['count']==r['farHits']
        r['probe']=p
    return rows,dict(a,probe=sha(path),input=sha(src),file=mp.name)
assert __debug__
cams,proof=zip(*(check(k) for k in range(3)))
assert len(set(p['layers'] for p in proof))==1
total=sum(cams,[])
def aggregate(rows):
    def count(f):return sum(x[f] for x in rows)
    def avg(f,key):return math.fsum((x.get(f) or 0)*x.get(key,0) for x in rows)/sum(x.get(key,0) for x in rows)
    def rays(keys):
        data=[x['probe'][k] for x in rows for k in keys]
        def s(f):return sum(g[f] for g in data)
        stable=s('stable')
        return dict(n=s('n'),valid=s('support'),unknown=s('unknown'),stable=stable,better=s('better'),
           paired=[math.fsum(g['sums'][i] for g in data)/stable if stable else None for i in range(3)],
           actors=dict(sum((Counter(g['actors']) for g in data),Counter())),
           frames=sum(any(x['probe'][k]['n'] for k in keys) for x in rows))
    stats={f:count(f) for f in ('fullN','missingHits','wrongHits','spillHits','spillN','clearHits','clearN','grayN','grayHits','farHits','rays','covered')}
    stats.update({f:avg(f,f+'N') for f in ['core','full','rim','timeNear']})
    stats.update({f:avg(f,'spillN') for f in ['nearMAE','nearOmni']})
    stats.update({f:sum(x['probe'][f]['count'] for x in rows) for f in ['staticGray','dynamicGray','thinGray']})
    stats.update({f:math.fsum(x['closeGray'][f] for x in rows)/stats['grayHits'] for f in ['static','dynamic','env']})
    stats.update({f:math.fsum(x[f] for x in rows)/len(rows) for f in ('mae','omni')})
    stats.update(near=rays(['near']),far=rays(['far']),all=rays(['near','far']),frames=len(rows),
        timePairs=sum(x.get('timeN',0)>0 for x in rows),bodyFrames=sum(x['fullN']>0 for x in rows))
    return stats
stats=list(map(aggregate,cams))
overall=aggregate(total)
assert (overall['grayHits'],overall['grayN'])==(38539,8582720)
def intervals(i):
    ans=[]
    for j in i:
        if not ans or ans[-1][1]+1!=j:ans.append([j,j])
        else:ans[-1][1]=j
    return ans
spans=intervals(r['i'] for r in cams[2] if r['probe']['near']['actors'].get('3'))
def val(r,f):
    p=r['probe']
    if f in ('staticGray','dynamicGray','thinGray','outside'):return p[f]['count'],p[f]['spot']
    if f=='far':return p['far']['n'],p['far']['spot']
    if f=='ray':return r['rayHits'],r['spots'][f]
    if f in ('missing','wrong','spill'):return r[f+'Hits'],r['spots'][f]
    if f=='gap':
        return ((r['nearMAE']-r['nearOmni']) if r['spillN']>=1000 else 0),r['spots'][f]
    if f=='timeNear' and r.get('timeNearN',0)<300:return 0,None
    return r.get(f) or 0,r['spots'].get(f)
spec={
 'ray':('近车疑似错挡','格'),'far':('带外疑似错挡','格'),'wrong':('车身身份冲突','像素'),
 'missing':('本车贡献不足','像素'),'staticGray':('静态主导灰斑','像素'),'dynamicGray':('动态主导灰斑','像素'),
 'thinGray':('灰斑处静态覆盖低','像素'),'spill':('近车轮廓越界','像素'),'outside':('远处动态越界','像素'),
 'timeNear':('近车帧间变化','色阶'),'gap':('近车误差差距','色阶'),'mae':('全图误差','色阶')}
def metric(f,v):
    label,unit=spec[f]
    if f=='gap':return f'高于 OmniRe {v:.2f} 色阶'
    if unit=='色阶':return f'平均 {v:.2f} 色阶'
    return f'{v:,} {unit}'
def event(k,i,f,kind=None,detail=None):
    r=cams[k][i]
    v,spot=val(r,f)
    assert v>0 and spot is not None
    return dict(cam=k,i=i,kind=kind or spec[f][0],score=v,detail=detail or metric(f,v),x=spot[0],y=spot[1],metric=f)
pins=[event(2,135,'ray','黑车 a3','车窗外亮带 · 对照静态层与深度'),
      event(0,23,'staticGray','正前路面','静态层主导 · 车道线附近'),
      event(0,153,'wrong','车辆重叠','前车与后车身份冲突'),
      event(1,172,'dynamicGray','工程车 a1','案例 2 · 检查上缘'),
      event(2,58,'dynamicGray','深色车 a17','案例 3 · 检查车顶'),
      event(2,63,'far','深色车 a17','检查 9 格带以外的异常'),
      event(1,150,'missing','左前车身','查看画面左边缘的车身覆盖')]
events=list(pins)
for k,rows in enumerate(cams):
    for f in spec:
        used=[ev['i'] for ev in pins if ev['cam']==k and ev['metric']==f]
        for r in sorted(rows,key=lambda r:-val(r,f)[0]):
            if len(used)>=4:break
            i=r['i']
            if val(r,f)[0]<=0 or any(abs(i-j)<=5 for j in used):continue
            used.append(i)
            events.append(event(k,i,f))
events.sort(key=lambda x:(x['i'],x['cam']))
metrics=['i','core','full','rim','spill','ray','gray','mae','omni','depth','timeNear']
data=dict(fps=10,frames=199,events=events,cameras=[dict(name=n,file=f+'.mp4',rows=[{m:r.get(m) for m in metrics} for r in rr]) for n,f,rr in zip(names,files,cams)])
import colorsys
def paint(j):
    rgb=colorsys.hsv_to_rgb(int(180*((j*.618+.47)%1))/180,188/255,253/255)
    return '#'+''.join(f'{round(c*255):02x}' for c in rgb)
data['palette']={str(a-1):paint(j) for j,a in enumerate(proof[0]['actors'])}
for c,rows in zip(data['cameras'],cams):
    for x,r in zip(c['rows'],rows):x['actors']=r['actors']
export('data.js',data,'window.HEALTH=')
evidence=dict(overall=overall,byCamera=stats,cameras=names,assets=proof,events=len(events),anchors=pins,
   a3_right_near_intervals=spans,probeCode=sha(H/'probe.py'),updates=0,exact_rgb=597)
export('evidence.json',evidence)
shutil.copyfile(H/'view.html',D/'index.html')
print('verified',len(total),'events',len(events),'a3',spans)
from urllib.parse import quote
assert spans==[[68,198]]
def anchor(ev):
    return 'index.html#cam={cam}&amp;frame={i}&amp;kind='.format(**ev)+quote(ev['kind'])
def table(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+q+'</th>' for q in labels.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(n):return f'{n:,}'
def p(n):return f'{100*n:.2f}%'
def parts(vec):return [f'{x:.2f}' for x in vec]
rows=list(zip(names+['合计'],stats+[overall]))
g=overall['all']
t1=table('相机 近带命中/可比 带外命中/可比 静态可比数 完整合成 仅静态 OmniRe 静态改善率',
 [[n]+[fmt(s[key]['n'])+' / '+fmt(s[key]['valid']) for key in ['near','far']]+[fmt(s['all']['stable'])]+parts(s['all']['paired'])+[p(s['all']['better']/s['all']['stable'])] for n,s in rows])
t2=table('相机 近车灰斑 灰斑率 静态贡献 动态贡献 环境贡献 近车误差·20K 近车误差·OmniRe',
 [[n,fmt(s['grayHits']),p(s['grayHits']/s['grayN'])]+[p(s[q]) for q in ['static','dynamic','env']]+parts([s['nearMAE'],s['nearOmni']]) for n,s in rows])
t3=table('相机 有车画面 核心贡献 车身贡献 边缘贡献 本车不足 他车主导 帧间变化',
 [[n,s['bodyFrames']]+[p(s[z]) for z in ['core','full','rim']]+[fmt(s['missingHits']),fmt(s['wrongHits']),f"{s['timeNear']:.2f}"] for n,s in rows])
review=''.join(f'<a class="case" href="{anchor(ev)}"><small>{names[ev["cam"]]}　{ev["i"]:03d} ↗</small><b>{ev["kind"]}</b><span>{ev["detail"]}</span></a>' for ev in pins)
keys=['ray','far','staticGray','dynamicGray','wrong','timeNear','gap','missing','thinGray','outside','mae','spill']
traces=[dict(key=f,label=spec[f][0],unit=spec[f][1],
 cells=[[[round(v,3),*(spot or [.5,.5])] if (spot and (v>0 or f in ('timeNear','gap','mae'))) else [0,.5,.5] for v,spot in [val(r,f) for r in rr]] for rr in cams]) for f in keys]
template=(H/'report_template.html').read_text('utf8')
for a,b in {'@@cards':review,'@@check':proof[0]['origin'],'@@ray':t1,'@@gray':t2,'@@own':t3,
             '@@count':str(len(events)),'@@traces':json.dumps(traces,ensure_ascii=False,separators=(',',':'))}.items():
    assert a in template
    template=template.replace(a,b)
(D/'report.html').write_bytes(template.encode())
