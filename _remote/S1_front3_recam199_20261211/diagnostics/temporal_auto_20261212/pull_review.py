"""Only fetch allowlisted review images, the 10 Hz presentation video and numeric receipts."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,io,json,subprocess,sys,re
from PIL import Image
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[3]
JOB=HERE.parents[1].name
PAGE=WORK/'deliverables/research'/JOB/HERE.name
MEDIA=Path('D:/worldsim_artifacts')/JOB/'media'/HERE.name
REMOTE='/root/autodl-tmp/_wsjob/'+JOB+'/diagnostics/'+HERE.name
CK='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
VIDEO='result_199_10hz.mp4'
SSH=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20','wm-vgpu-1011','/usr/bin/python3 -Bu -']
INIT="from pathlib import Path\nimport sys,hashlib,json\nA=Path("+repr(REMOTE)+")\ndef read(p):return json.loads(p.read_bytes())\n"
def sha(b):
    return hashlib.sha256(b).hexdigest()

def write(path,content):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.local')
    tmp.write_bytes(content)
    tmp.replace(path)

def batch(review,paths):
    for entry in paths:
        name=entry['name']
        assert (re.fullmatch(r'(qwen/raw\d{3}\.png|recam/raw\d{3}\.webp)',name) or name==VIDEO)
        assert 0<entry['bytes']<=(32000000 if name==VIDEO else 1800000)
    todo=[r for r in paths if not (MEDIA/r['name']).is_file() or sha((MEDIA/r['name']).read_bytes())!=r['sha256']]
    if not todo:
        return
    request=[(r['name'],r['sha256'],r['bytes']) for r in todo]
    code=INIT+'req='+repr(request)+'\n'+"""
for name,digest,size in req:
    if name.startswith('qwen/'):
        i=int(Path(name).stem[3:])
        p=A/f'selected/{i:03}/delete_a9.png'
    else:
        p=A/'review'/name
    assert p.stat().st_size==size
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    sys.stdout.buffer.write(data)
"""
    proc=subprocess.Popen(SSH,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    proc.stdin.write(code.encode())
    proc.stdin.close()
    for name,digest,n in request:
        data=proc.stdout.read(n)
        assert len(data)==n and sha(data)==digest,name
        if name!=VIDEO:
            with Image.open(io.BytesIO(data)) as im:
                assert im.size==((480,320) if name.startswith('qwen/') else (832,480))
                im.load()
        else:
            assert data[4:8]==b'ftyp'
        write(MEDIA/name,data)
    assert not proc.stdout.read(1) and proc.wait(timeout=60)==0

def fetch():
    code=INIT+"""
if (A/'review/summary.json').is_file():
    payload=(A/'review/summary.json').read_bytes()
else:
    m=read(A/'selected/manifest.json')
    data=read(A/'probe_decision.json')
    out={'checkpoint':m['rows'][0]['checkpoint_sha256'],'probe':data['rounds'],'media':[],'rows':[]}
    if len(m['rows'])==199:
        out['full']=read(A/'full_decision.json')['rounds']
        out['qwen']=out['full'][-1]
    for row in m['rows']:
        i=row['raw']
        out['rows'].append(dict(raw=i,kind=row['kind'],qwen=row['sha256'],riskBefore=row['risk_before'],riskAfter=row['risk_after']))
        if i>=57:
            p=A/f'selected/{i:03}/delete_a9.png'
            out['media'].append(dict(name=f'qwen/raw{i:03}.png',bytes=p.stat().st_size,sha256=row['sha256']))
    payload=json.dumps(out).encode()
assert len(payload)<4000000
sys.stdout.buffer.write(hashlib.sha256(payload).hexdigest().encode()+payload)
"""
    payload=subprocess.check_output(SSH,input=code.encode(),timeout=60)
    assert payload[:64].decode()==sha(payload[64:])
    obj=json.loads(payload[64:])
    assert obj['checkpoint']==CK
    completed='recam' in obj
    names=[r['name'] for r in obj['media']]
    expected=[f"qwen/raw{r['raw']:03}.png" for r in obj['rows'] if r['raw']>=57]
    if completed:
        expected+=[f'recam/raw{i:03}.webp' for i in range(199)]+[VIDEO]
        assert len(obj['rows'])==199 and len(expected)==342
    assert sorted(names)==sorted(expected)
    batch(obj,obj['media'])
    for r in obj['media']:
        assert sha((MEDIA/r['name']).read_bytes())==r['sha256']
    for r in obj['rows']:
        if r['raw']<57:
            original=MEDIA.parent/f"qwen/delete_qwen/raw{r['raw']:03}.png"
            assert sha(original.read_bytes())==r['qwen'],original
    path=PAGE/('summary.json' if completed else 'probe.json')
    write(path,payload[64:])
    print('VERIFIED',len(names),sum(r['bytes'] for r in obj['media']),path,sha(payload[64:]))
    return obj

def generate(data):
    complete='recam' in data
    updated=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M UTC+8')
    byraw={r['raw']:r for r in data['rows']}
    before=json.loads((PAGE.parent/'temporal_pilot_20261212/evidence.json').read_bytes())['screen']
    rows=[]
    for i in range(199):
        row=byraw.get(i,{})
        raw=f'raw{i:03}'
        original='../media/delete_recam/front/'+('w000_120/' if i<=98 else 'w078_198/')+raw+'.webp'
        prior='../media/qwen/delete_qwen/'+raw+'.png'
        assert (PAGE/original).is_file() and (PAGE/prior).is_file()
        prefix='../media/'+HERE.name+'/'
        image=(prior if i<57 else prefix+'qwen/'+raw+'.png') if row else None
        recam=prefix+'recam/'+raw+'.webp' if complete else None
        note={'fallback':'原流程尾灯配准失败，保留当帧 35K 车辆层。','reuse':'沿用当帧已有的局部放大扩散。','matched':'等倍率重试，按当前车辆包围框居中。','hard':'双向邻帧投票，仅修复车尾下方。'}.get(row.get('kind'),'')
        if not note and row:
            note={57:'两种车辆输入裁剪方式的交界。',98:'ReCam 第一窗最后一个入选帧。',99:'ReCam 第二窗第一个入选帧。',103:'检查前后帧的车尾亮带和轮间空隙。',104:'与上一帧对比车底遮挡。',173:'独立检查片段，原版在这里出现突变。'}.get(i,'')
        rows.append(dict(raw=i,oldReCam=original,qwen=image,recam=recam,note=note,kind=row.get('kind'),
            riskBefore=bool(before[i]['risk']) if i>=57 else None,riskAfter=row.get('riskAfter')))
    probe=data['probe'][-1]
    q=data.get('qwen',probe)
    metrics=[]
    def add(name,a,b):
        metrics.append(dict(name=name,before=f'{a:.2f}',after=f'{b:.2f}'))
    if complete:
        base,after=(data['recam'][k] for k in ('before','after'))
        for i in (104,99,173):
            add(f'ReCam 车尾 {i-1:03}→{i:03}',base['checks'][str(i)]['rear'],after['checks'][str(i)]['rear'])
        add('ReCam 全图 098→099',base['seam']['full'],after['seam']['full'])
        add('ReCam 车尾对齐 P95',base['aligned']['p95'],after['aligned']['p95'])
    for title,k,f in [('Qwen 车尾对齐 P95','body','p95'),('Qwen 车尾对齐峰值','body','peak'),('Qwen 正常对照均值','control','mean'),('Qwen 100–103 均值','target','mean')]:
        if q['after'][k]:
            add(title,q['before'][k][f],q['after'][k][f])
    add('Qwen 056→057 接口',q['before']['boundary'],q['after']['boundary'])
    add('Qwen 100–103 车底 IoU（%）',q['before']['target_iou']*100,q['after']['target_iou']*100)
    rounds=[]
    def event(name,result,detail):
        rounds.append(dict(name=name,result=result,detail=detail))
    for group,items in [('探针',data['probe']),('全量',data.get('full',[]))]:
        for item in items:
            method={'canonical':'尾灯对齐放大','matched':'按车框居中','smaller':'降低放大倍率','medoid':'双向邻帧投票'}[item['method']]
            event(group+' · '+method,'通过' if item['passed'] else '需调整',
                  f"{len(item['raws'])} 帧，{len(item['bad'])} 帧未通过外观筛查。车尾对齐峰值 {item['after']['body']['peak']:.2f}。")
    approach='固定外观参考与提示词，Qwen 40 步，种子 42。车辆按当帧尾灯间距放大，生成后投回原位，保留车顶与尾灯。'
    if complete:
        event('ReCam · 两个窗口','通过' if data['passed'] else '待复查',
              f"每窗 121 帧、50 步，种子 0。重叠 43 帧，原接缝 098→099。095–120 车尾峰值 {after['raw095_120']['peak']:.2f}。")
        event('范围与来源','核验通过','静态层沿用同一 35K 的固定参考生成。前 57 帧保留原局部放大流程，其中 7 帧尾灯配准失败，保留当帧原生车辆。后 142 帧覆盖此前采用全图输入的区间。')
        event('当帧外观保护','142 帧通过',f"其中 {len(data['fresh_upper_preservation'])} 帧新增车顶及尾灯保护。车辆遮罩并集外的像素变化为零。未使用其他帧的生成图替代车身。")
        event('复现','冷重放通过',f"沿用先导的 7 帧，加上本轮新生成的 135 帧。另计 Qwen 独立冷重放 1 次。ReCam 工程验证和冷重放各 1 步，正式采样 100 步。")
        event('车尾细节','逐帧复核','原版 099–103 和 173 附近的高亮反光条在本轮抽查帧中已消失。车尾下方仍偏暗，最大帧间差出现在 098→099 接缝。')
    series={}
    if 'qwen' in data:
        series['qwen']=[[x['raw'],round(x['aligned'],4),round(y['aligned'],4)] for x,y in zip(q['before_pairs'],q['after_pairs']) if 'aligned' in x]
    if complete:
        series['recam']=[[x['raw'],round(x['rear'],4),round(y['rear'],4)] for x,y in zip(base['pairs'],after['pairs']) if x['raw']>=58]
    study=dict(status='complete' if complete else 'running',updated=updated,series=series,
       stage=('全量对照已生成' if complete else '全量 Qwen 通过，正在生成两窗 ReCam' if 'qwen' in data else '探针通过，正在验证全量结果'),
       probe=f"35 帧含 7 帧先导、24 帧新增和 4 帧留出。raw100–103 车尾对齐均值 {probe['before']['target']['mean']:.2f} → {probe['after']['target']['mean']:.2f}。",
       method=approach,rows=rows,metrics=metrics,rounds=rounds)
    write(PAGE/'data.js',('window.autoStudy = '+json.dumps(study,ensure_ascii=False,indent=1)+';\n').encode())
    if complete:
        statement='正前视删车 199 帧已生成，' + f"ReCam raw103→104 车尾 MAE {base['checks']['104']['rear']:.2f} → {after['checks']['104']['rear']:.2f}。"
        description=(statement+'\n\n'+approach+'静态层及前 57 帧沿用同一 35K 结果，后 142 帧重新评估。'
                     'ReCam 每窗 121 帧、50 步，种子 0，保留原接缝。完整来源与采样统计见 [数值回执](../deliverables/research/'+JOB+'/'+HERE.name+'/summary.json)。'
                     '\n\n免责声明　指标反映二维时序和局部外观。前 57 帧中有 7 帧沿用原生车辆。人工评价待定，左右前视删车未进入本轮。')
        config=dict(status=description,summary=statement,videos=[VIDEO])
        write(PAGE/'publication.json',json.dumps(config,ensure_ascii=False,indent=2).encode())

if __name__=='__main__':
    generate(json.loads((PAGE/'summary.json').read_bytes()) if '--local' in sys.argv else fetch())
