"""Rebuild the lightweight scene-065 scorecard only from closed evaluation receipts."""
import os,json,hashlib,math,sys
from pathlib import Path
from html import escape
from datetime import datetime,timezone,timedelta
B=Path(__file__).resolve().parent
D=B/'benchmark'
J=Path('/root/autodl-tmp/_wsjob')
U='s1_vehicle_b6_20261229'
V='s1_vehicle_guarded_20261230'
NAMES={'L':'B0','K':'B1','P':'B2','Q':'B1+B2','U':'B6','V':'B6 逐车保护','Z':'原版'}
FOLDERS=dict(L='s1_vehicle_knn_20261229',K='s1_vehicle_knn_20261229',P='s1_vehicle_staged_20261229',
             Q='s1_vehicle_joint_20261229',U=U,V=V)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(tag,omni=False):
    src=D/(tag+'.json')
    r=read(src)
    name=NAMES[tag[0]]
    i=int(omni)
    a,g,e=r['native'],r['geometry'],r['evidence']
    assert r['status']=='PASS' and e['tag']==tag and r['training_views']==[480,597]
    assert r['fitted_on_117_evaluation_views']==[False,True] and r['optimizer_updates']==0
    assert len(a['views'])==117 and a['actors']==15 and a['crops']==377 and a['omitted']==['a18']
    assert g['all']['units']==48 and g['all']['beams']==6359 and g['road']['visible']['n']==890
    assert e['step']==int(tag[1:])*1000
    f=g['road']['deleted_a3_proxy'][i]
    assert f is None or f['n']==33607
    row=dict(name='OmniRe 40K' if omni else name,tag='Omni' if omni else tag,
             step=40000 if omni else e['step'],checkpoint=e['omni_checkpoint' if omni else 'checkpoint'],
             source='benchmark/'+src.name,sha256=sha(src),
             **{k:v[i] for k,v in a['whole']['all'].items()},
             vehicle=a['actor_equal_lpips'][i],crop=a['observation_equal_lpips'][i],
             **{k:g['all'][k][i] for k in ('success','le2','good','covered','solo_good')},
             road=g['road']['visible']['good'][i],removed=f and f['good'],
             a3=g['groups']['a3_raw079']['good'][i],a17=g['groups']['a17']['good'][i],
             without19=g['groups']['without_a19']['good'][i],
             cars={k:v['crop_lpips'][i] for k,v in a['by_actor'].items()})
    if not omni and tag.endswith('10'):
        base=B.parent/FOLDERS[tag[0]]
        t=read(base/f'tail_actor_{tag}.json')
        assert t['status']=='PASS' and t['training_only'] and t['tag']==tag and t['actor']=='a18'
        assert t['raw']==[197,198] and t['views']==6 and t['updates']==0 and t['checkpoint']==e['checkpoint']
        row.update(a18=t['gaussians'],peak=t['totals']['full_max_delta'])
        if tag.startswith(('V','U')):
            receipt=read(base/f'records/{tag}.json')
            assert receipt['checkpoints'][tag]['sha']==row['checkpoint'] and receipt['matched_draws']==10000
    return row
def track(path):
    if not path.is_file() or not path.stat().st_size:return
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-100000))
        for s in reversed(f.read().splitlines()):
            try:r=json.loads(s)
            except ValueError:continue
            if math.isfinite(r['loss']):
                return dict(step=r['step'],gaussians=r['dynamic_points'],peak_mib=r.get('memory_peak_mib'))
            raise ValueError('Nonfinite loss')
def live(name):
    p=J/name
    formal='U05' if name==U else 'V05'
    traces=[p/formal/'job'/i/'steps.jsonl' for i in ('formal_R','formal_SH')]
    traces.extend(p/'scale_z'/str(s)/'run/steps.jsonl' for s in range(10000,25001,5000))
    status=next((v for v in map(track,traces[::-1]) if v),dict(step=0))
    sp=p/'test/job/passed.json'
    if sp.exists():
        t=read(sp)
        assert t['full_restore']['exact'] and t['cuda_s']>=600 and t['transition_step']==2001 and t['replay_n']==11
        status.update(smoke=dict(cuda_s=t['cuda_s'],preview=t['preview']['views'],restore=t['full_restore']['leaves'],
                      replay=t['replay_n'],max_delta=t['loss_max_abs'],sha=sha(sp)))
    return status
def gather():
    q=B.parent/FOLDERS['Q']/'recovery_q10/evaluation_q10.json'
    assert sha(q)=='fc3dda6d1e5c297b68cbc9a8102adaa7086d41279646242a3aaaab30bfd28515'
    rows=[score(t+'10') for t in 'LKPQ']
    for t in 'UV':
        if (D/(t+'10.json')).is_file() and (B.parent/FOLDERS[t]/'records'/(t+'10.json')).is_file():
            rows.append(score(t+'10'))
    high=[]
    for t in 'UV':
        if (B/'records'/(t+'25.json')).exists():
            high.extend([score(t+k) for k in ('15','20','25')])
    if high:high.extend([score('Z25'),score('Z25',True)])
    r=read(B/'audit_b6.json')
    assert r['script_sha256']==sha(B/'audit_b6.py')
    events=[e for leg in r['legs'] if leg['mode']=='formal' for e in leg['events'] if not e['missing']]
    x=next(e for e in events if e['step']==600)
    y=next(e for e in events if e['step']==700)
    audit=dict(first=x['qualified'],no_hr=sum(a['lineage']['parents_without_observed_hr'] for a in x['actors'].values()),
               old_cut=y['old_capacity_cut'],cap=y['cap'],after=y['after'],tail=y['actors']['a18']['after'])
    pairs={}
    for p in sorted(D.glob('?10_vs_?10.json')):
        pair=read(p)
        if pair['order']==p.stem.split('_vs_'):
            pairs[p.stem]={k:pair['metrics'][k] for k in ('actor_equal_lpips','psnr','lpips','good')}
    decision=read(B/'decision_10k.json')
    assert all(sha(B/k)==h for k,h in decision['inputs'].items())
    final={}
    if high:
        top=read(B/'records/U25.json')
        tail=read(D/'tail_U25.json')
        assert top['status']==tail['status']=='PASS' and top['checkpoint']==tail['checkpoint']==high[2]['checkpoint']
        assert top['formal']['updates']==top['matched_draws']==25000
        final=dict(checkpoint=top['checkpoint'],steps=top['matched_draws'],costs=top['billing'],
            formal=top['formal'],engineering=top['engineering'],a18=tail['gaussians'],peak=tail['totals']['full_max_delta'])
        for k in ('U25_vs_Z25','U25_vs_Omni'):
            pair=read(D/(k+'.json'))
            assert pair['checkpoints'][0]==top['checkpoint']
            pairs[k]={m:pair['metrics'][m] for m in ('actor_equal_lpips','psnr','lpips','good')}
    return dict(decision=decision,final=final,scene='065',time=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M'),
                scores=rows,scaling=high,b6=live(U),guarded=live(V),events=audit,pairs=pairs,
                q10=sha(q),candidate=sha(B.parent/V/'frozen.json'))
def fmt(n):
    if n is None:return '—'
    if isinstance(n,int):return f'{n:,}'
    return f'{n:.5f}' if abs(n)<1 else f'{n:.3f}'
def table(rows,fields,best=True):
    out=['<div class="scroll"><table><thead><tr><th>配置</th>']
    out.extend('<th>'+label+'</th>' for label,k,s in fields)
    out.append('</tr></thead><tbody>')
    for r in rows:
        out.append('<tr><th>'+escape(r['name'])+'</th>')
        for _,key,d in fields:
            n=r.get(key)
            active=bool(best and d and n is not None and all(d*n>=d*x[key] for x in rows if x.get(key)!=None))
            out.append(('<td class="best">' if active else '<td>')+fmt(n)+'</td>')
        out.append('</tr>')
    return ''.join(out)+'</tbody></table></div>'
STYLE="""
:root{color-scheme:dark;--bg:#0a111a;--panel:#101c2a;--line:#27374b;--muted:#a5b7c9;--fg:#ebf2f8;--mint:#5de4c1;--accent:#f6ba76}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1190px;margin:auto;padding:40px 4vw 64px}header,section,footer{padding:25px 0;border-top:1px solid var(--line)}header{border-top:3px solid var(--mint)}.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(28px,4vw,40px);letter-spacing:-.8px;line-height:1.35}h2{font-size:21px}small,.meta,p,footer{color:var(--muted)}small,.meta{font-size:13px}.meta{letter-spacing:.5px;margin-bottom:14px}.tag,b,.best,summary{color:var(--mint)}.tag{font-weight:650;letter-spacing:1px}strong{color:var(--fg)}.risk{color:var(--accent)}.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.tile{padding:16px 18px;background:var(--panel);border-radius:9px}.num{display:block;font-size:26px;line-height:1.55;font-weight:600;letter-spacing:-.5px;font-variant-numeric:tabular-nums}.meter{height:4px;border-radius:2px;background:var(--line);margin-top:10px;overflow:hidden}.meter div{height:100%;background:var(--mint)}
.scroll{overflow:auto;border-radius:8px;border:1px solid var(--line);margin:10px 0 14px}table{border-spacing:0;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:11px 13px;border-bottom:1px solid var(--line);font-weight:400}thead th,th:first-child{background:var(--panel);font-weight:600}thead th{font-size:13px;color:#c0cfdd}th:first-child{position:sticky;left:0;text-align:left}tr:last-child td,tbody tr:last-child th{border:none}tbody tr:hover td{background:#193043}.flow{display:flex;align-items:stretch;margin:12px 0 18px;gap:7px}.flow span{display:flex;align-items:center;justify-content:center;flex-direction:column;flex:1;text-align:center;padding:14px 4px;background:var(--panel);border-radius:6px;border-top:2px solid #447aa2;font-size:14px}.flow span:nth-of-type(3),.flow span:nth-of-type(4){border-color:var(--mint)}.flow i{align-self:center;color:var(--muted);font-style:normal}summary{cursor:pointer;padding:6px 0}details{margin-top:8px}code{font:12px/1.7 Consolas,monospace;overflow-wrap:anywhere}footer{font-size:13px}ol{margin:0;padding-left:1.4em}li{margin:6px 0}
@media(max-width:760px){main{padding:18px 4vw}.tiles{grid-template-columns:1fr;gap:8px}.tile{padding:12px 14px}.flow{flex-direction:column;gap:3px}.flow span{padding:7px;flex-direction:row;gap:10px}.flow i{line-height:1;transform:rotate(90deg)}th,td{padding:9px 11px}body{font-size:14px}}
"""
def render(x):
    rows=x['scores']
    names={r['tag']:r for r in rows}
    u,v,a=x['b6'],x['guarded'],x['events']
    def tile(label,p,done):
        step=p['step']
        top=25000 if label=='B6' else 10000
        msg='已核验 10K' if done else ('正式训练记录' if step else '等待正式训练')
        if label=='B6':msg=('已核验 25K' if x.get('final') else '已选定 · 放大至 25K')
        return f'<div class="tile"><small>{label} · {msg}</small><span class="num">{step:,} <small> / {top:,} 步</small></span><div class="meter"><div style="width:{min(100,100*step/top):.3f}%"></div></div></div>'
    main=[('车辆 LPIPS ↓','vehicle',-1),('全图 LPIPS ↓','lpips',-1),('PSNR ↑','psnr',1),('SSIM-Y ↑','ssim_y',1),
          ('配准 / 48 ↑','success',1),('≤ 2 px ↑','le2',1),('双目深度 / 6,359 ↑','good',1)]
    extra=[('独立车层 ↑','solo_good',1),('剔除 a19 ↑','without19',1),('黑色轿车 / 313 ↑','a3',1),
           ('a17 / 863 ↑','a17',1),('路面 / 890 ↑','road',1),('删车路面 / 33,607 ↑','removed',1),
           ('a18 点数','a18',0),('a18 最大色差','peak',0)]
    order=sorted(rows[0]['cars'],key=lambda v:int(v[1:]))
    cars=[dict(name=a,**{r['tag']:r['cars'][a] for r in rows}) for a in order]
    pairs=[]
    for k,r in x['pairs'].items():
        t,b=k.split('_vs_')
        if t in names and b in names:
            m=r['actor_equal_lpips']
            pairs.append(dict(name=names[t]['name']+' 相对 '+names[b]['name'],gain=m['gain'],
                lo=m['ci95'][0],hi=m['ci95'][1],p=r['psnr']['gain'],d=names[t]['good']-names[b]['good']))
    paired=table(pairs,[('车辆 LPIPS 改善','gain',0),('95% 下界','lo',0),('95% 上界','hi',0),('PSNR 变化','p',0),('深度命中变化','d',0)])
    lead=x['decision']['conclusion']
    events=x['decision']['evidence']
    budget=[]
    def charge(name,charges):
        budget.append(dict(name=name,updates=charges['formal']['updates'],h=charges['formal']['training_cuda_s']/3600,
            tests=charges['smoke']['updates'],eh=charges['smoke']['training_cuda_s']/3600,
            replays=charges['replay']['updates'],rs=charges['replay']['training_cuda_s']))
    for k,e in events.items():
        charge(names[k]['name']+' 10K',e['costs'])
    if x['final']:
        charges={kind:{key:sum(r[key] for r in x['final']['costs'] if r['kind']==kind) for key in ('updates','training_cuda_s')} for kind in ('formal','smoke','replay')}
        charge('B6 累计 25K',charges)
    cost=table(budget,[('正式步数','updates',0),('正式 GPU 小时','h',0),('短跑更新','tests',0),
                ('短跑 GPU 小时','eh',0),('重放步数','replays',0),('重放 GPU 秒','rs',0)],False)
    counts=table([dict(name=names[k]['name'],**v) for k,v in events.items()],[('动态增密次数','events',0),('超额裁减旧点','capacity_old',0),
        ('原生筛选裁减旧点','native_old',0),('分裂后两子点均被拒','split_double_rejection',0),('尾车点数','a18_points',0)],False)
    arch=[('三目图像与标定','轨迹 · 激光深度'),('RGB 分辨率切换','第 500 步升至 960'),('逐车核验','观测 · 屏幕梯度'),('容量分配与剪枝','父点排序 · 保护弱车'),('三目留出评测','10K 选型 → 25K')]
    flow='<i>→</i>'.join('<span>'+s+'<small>'+t+'</small></span>' for s,t in arch)
    smoke=u['smoke']
    high=''
    if x['scaling']:
        highrows=[dict(t,name=t['name']+' '+str(t['step']//1000)+'K' if t['tag']!='Omni' else t['name']) for t in x['scaling']]
        m=x['pairs']['U25_vs_Z25']
        lo,hi=m['actor_equal_lpips']['ci95']
        w=x['final']
        champion=highrows[2]
        z=highrows[3]
        lead=f"B6 已完成 25K。车辆 LPIPS 为 {champion['vehicle']:.5f}，相对同步数原版变化 {champion['vehicle']-z['vehicle']:+.5f}，双目深度达标 {champion['good']:,} 束。"
        high='<section><h2>25K 同图对照</h2>'+table(highrows,main,False)
        high+=f"<p>相对原版，B6 的车辆 LPIPS 降幅为 {m['actor_equal_lpips']['gain']:+.5f}，时间块配对 95% 区间为 [{lo:+.5f}, {hi:+.5f}]。黑色轿车第 79 帧命中 {champion['a3']} / 313 束，尾段车辆 a18 留存 {w['a18']} 个高斯，删除后最大浮点色差为 {w['peak']:.5f}。</p>"
        high+='<p>OmniRe 无人体模型版在 597 张图上训练，包含本实验的 117 张留出图，仅作同图拟合参照。原版为固定的 Z25。</p>'
        high+='<details><summary>25K 逐车外观与几何</summary>'
        high+=table([dict(name=a,**{r['tag']:r['cars'][a] for r in highrows}) for a in order],[(r['name'],r['tag'],-1) for r in highrows],False)
        high+=table(highrows,extra[:-2],False)+'</details></section>'
    records=''.join('<div>'+r['name']+' · '+r['tag']+'<br><code>'+r['source']+' · '+r['sha256']+'</code></div>' for r in rows+x['scaling'])
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Scene 065 · 车辆重建选型</title><style>{STYLE}</style></head><body><main>
<header><div class="row meta"><span class="tag">SCENE 065　/　车辆重建</span><span>{x['time']} 北京时间 · 进度快照</span></div>
<h1>{'B6 · 25K 重建对标' if high else '10K 选型与逐车增密'}</h1><p>{lead}</p>
<div class="tiles"><div class="tile"><small>已核验的 10K 配置</small><span class="num">{len(rows)} <small>组 · 每组 117 个视图</small></span></div>{tile('B6',u,'U10' in names)}{tile('逐车保护版',v,'V10' in names)}</div></header>{high}
<section><h2>10K 留出集表现</h2><p>B0 为低学习率基线。B1 改用逐车三近邻初始化，B2 分阶段增加高斯预算。B6 在 B2 上提前切换 RGB 分辨率。</p>
{table(rows,main)}<small>绿色为同列最优。三目共 39 个留出时刻，原色图不做颜色校正。车辆 LPIPS 先对每辆车的裁片求均值，再对 15 辆车等权平均，共 377 个裁片。配准失败计入 48 组分母。</small>
<details><summary>逐车 LPIPS 与配对区间</summary>{table(cars,[(r['name'],r['tag'],-1) for r in rows],False)}{paired}<small>车辆改善取前组相对后组的 LPIPS 降幅。对同一场景的 20 个时间块做 5,000 次配对重采样，区间反映时序波动。</small></details></section>
<section><h2>几何、删车效果与尾段车辆</h2>{table(rows,extra)}
<p>独立车层使用同一批 6,359 束激光。剔除 a19 后保留 4,629 束。黑色轿车为 a3，检查第 79 帧正前与右前共视区域。删车路面使用固定投影证据衡量覆盖及深度。</p>
<p>尾段车辆 a18 未进入 15 车均值。单独在第 197、198 帧的六个训练视图删除它，记录整幅浮点图的最大绝对变化。点数与成像影响分别列出。</p></section>
<section><h2>逐车保护版的训练路径</h2><div class="flow" aria-label="训练组件与数据流">{flow}</div>
<p>前 499 步使用 480 × 320 的 RGB 图像，第 500 步切换到 960 × 640。几何监督保持 480 × 320。第一个增密窗口覆盖第 500–600 步。</p>
<div class="tiles"><div class="tile"><small>B6 第 600 步候选父点</small><span class="num">{a['first']:,}</span></div><div class="tile"><small>切换后无合格观测的父点</small><span class="num risk">{a['no_hr']:,} <small>占 {100*a['no_hr']/a['first']:.1f}%</small></span></div><div class="tile"><small>第 700 步因容量淘汰的旧点</small><span class="num risk">{a['old_cut']:,}</span></div></div>
<p>原始 B6 在第 700 步达到 {a['after']:,} 个动态高斯。这里的合格观测按高分辨率训练期间的几何可见性和置信度统计。</p>
<ol><li>切换时重置动态增密统计，保留已学权重和优化器状态。</li><li>要求同车至少两个不同时刻有有效身份标注，每个父点至少两次满足可见性、置信度及非零高分辨率 RGB 梯度条件。</li><li>按剩余容量安排复制与分裂。优先照顾合格车辆，再按观测次数校正后的平均梯度分配余量。</li><li>每车最多分裂当前点数减 8 个父点，点数不足 9 时暂停分裂，保留原生透明度、尺度及置信度筛选。单列实际存活和成像贡献。</li></ol>
<p>新配置从第 1 步独立重训。两组均完成 10K，只有原始 B6 入选 25K。</p>{counts}
<p>保护版避免了超额裁减，但原生筛选移除的旧点增加。相对原始 B6，右侧黑色轿车关键帧多命中 45 束，车辆 LPIPS 上升 0.00771，整体双目深度少命中 70 束。保留保护版记录，暂缓 B5 与 B7。</p></section>
<section><h2>训练开销与验收</h2>{cost}<p>按 CUDA 事件计时，评测、读写和归档时间另计。25K 的累计数据包含前 10K。</p><p>B6 的 GPU 工程验证耗时 {smoke['cuda_s']:.1f} CUDA 秒，完成 {smoke['preview']} 个视图预评测并进入第 2,001 步。恢复时逐项核对 {smoke['restore']:,} 项状态，重放 {smoke['replay']} 步最大损失差 {smoke['max_delta']:.2e}。工程更新与正式步数分开计量。</p>
<p>B1+B2 使用已完成的 10K 权重补做独立评测，没有增加训练步数。原始退出记录保留。</p>
<details><summary>评测路径和 SHA-256</summary>{records}<p>在服务器的策略目录执行 <code>CUDA_VISIBLE_DEVICES='' python -IB scorecard.py --snapshot</code> 重新读取评测回执。模型与训练状态留在服务器。</p></details></section>
<footer><strong>免责声明</strong>　这些结果来自单个场景。尾段训练视图和删车路面代理只用于诊断。逐车保护限制了分裂和超额裁减，透明度或尺度筛选仍可移除点。未完成验收的配置不参与排名。</footer></main></body></html>"""
def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    x=gather()
    page=render(x)
    d=J/V/'scorecard'
    if '--write' in sys.argv:d=B
    elif '--snapshot' not in sys.argv:
        print('Audit passed',len(x['scores']),x['b6']['step'],x['guarded']['step'])
        return
    d.mkdir(exist_ok=True)
    for f,data in [('selection.json',json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)),('index.html',page)]:
        tmp=d/('.'+f+'.tmp')
        tmp.write_text(data,encoding='utf-8')
        tmp.replace(d/f)
        print(f,len(data.encode()),sha(d/f))
if __name__=='__main__':main()
