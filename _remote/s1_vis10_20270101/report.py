"""Generate a dark offline report with optional, external, hashed contact sheets."""
import hashlib, json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(headers,rows,focus=None):
    head=''.join(f'<th>{h}</th>' for h in headers)
    data=''
    for row in rows:
        assert len(row)==len(headers)
        data+='<tr>'+''.join(('<td class="focus">' if i==focus else '<td>')+str(v)+'</td>' for i,v in enumerate(row))+'</tr>'
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{data}</tbody></table></div>'
def pct(n,d):
    return f'{n:,} / {d:,}（{100*n/d:.1f}%）' if d else '无样本'
def fmt(x):
    return f'{x:.3f}' if x is not None else '无样本'
BASE=H.parent/'s1_finish25_20270101'
if not BASE.is_dir():BASE=H.parent/'finish25'
def visibility(g):
    names=['G10','V10','F25']
    metrics=[('完整车身贡献 ↑','body'),('车身内沿贡献 ↑','rim'),('车外近邻贡献 ↓','near'),
       ('车外背景贡献 ↓','exterior'),('身份未定处贡献','unknown'),('车外激光命中处贡献 ↓','laser_visible'),
       ('删除对邻近背景的扰动 ↓','delete_change'),('删除后可核对背景误差 ↓','delete_reference'),
       ('横移原位置残留贡献 ↓','old'),('横移新位置贡献 ↑','arrive'),
       ('横移被遮挡处贡献 ↓','blocked'),('横移后错误占前景率 ↓','wrong_front')]
    models=g['models']
    def value(tag,key):return models[tag]['results'][key]
    rows=[]
    for label,key in metrics:
        if key not in g['paired']:continue
        c=g['paired'][key];n=value('G10',key)
        unit='' if key.startswith('delete_') else '%'
        factor=100 if unit else 1
        def size(f):return f"{factor*f:+.3f}"
        rows.append([label,str(c['n'])+' / '+format(n['samples'],',')]+
            [f"{factor*value(z,key)['value']:.3f}{unit}" for z in names]+
            [size(c['delta']),size(c['lo'])+' 至 '+size(c['hi'])])
    geom=table(['指标','车辆 / 采样点','旧版 10K','新版 10K','旧版 25K','新旧 10K 差','95% 区间'],rows,3)
    ids=sorted(value('G10','body')['by_car'],key=lambda x:int(x[1:]))
    def change(a,k):
        vals=[value(n,k)['by_car'].get(a) for n in names[:2]]
        if None in vals:return '—'
        return f"{(vals[1][0]-vals[0][0])*(1 if k.startswith('delete_') else 100):+.3f}"
    car=table(['车辆','车身','内沿','背景越界','激光命中','删除扰动','横移残留','新位置贡献'],
         [[a]+[change(a,k) for k in ['body','rim','exterior','laser_visible','delete_change','old','arrive']] for a in ids])
    data=[]
    for n,label in zip(names,['旧版 10K','新版 10K','旧版 新版 10K']):
        r=models[n]['gray']
        assert abs(sum(r[k] for k in ['static','dynamic','environment'])-r['n'])<1
        data.append([label,f"{int(r['n']):,}"]+[f"{100*r[k]/r['n']:.2f}%" for k in
            ['static','dynamic','environment','static_hole']])
    gray=table(['版本','灰斑像素数','静态贡献','动态贡献','环境透射','移除动态后静态不透明度不足 0.5 的占比'],data)
    return geom,car,gray
def report():
    data=read(H/'results.json');pr=read(H/'pair.json');g=read(H/'geometry.json')
    prev=read(BASE/'results.json')
    assert read(H/'front79.json')['order']==['real','G10','V10','F25','Omni40']
    match=read(H/'comparison.json')
    assert match['source']==sha(H/'results.json') and len(match['views'])==4
    assert data['status']==prev['status']=='PASS' and not pr['generative']
    for key,path in [('prior',BASE/'results.json'),('pair',H/'pair.json'),('geometry',H/'geometry.json')]:
        assert sha(path)==data['receipts'][key]
    m=dict(prev['model'],V10=data['model']);ed=data['edits']
    assert data['hold']['hold'] and data['hold']['checkpoint']==pr['checkpoint']==data['done']['checkpoint']
    assert ed['views']==83 and ed['actors']==14 and ed['delete_max']==0
    names=['G10','V10','F25','Omni40']
    columns=['项目','旧版 10K','新版 10K','旧版 新版 10K','OmniRe 40K']
    specs=[('车辆 LPIPS ↓','body','.5f'),('车辆及周围 LPIPS ↓','context','.5f'),('车辆 PSNR ↑','psnr','.2f'),
      ('车辆 SSIM ↑','ssim','.4f'),('持续运动车辆 LPIPS ↓','fast','.5f'),('左前困难组 LPIPS ↓','hard','.5f'),
      ('整图 LPIPS ↓','full','.5f'),('车外 PSNR ↑','outside','.2f'),('车旁灰斑率 ↓','gray','.3f'),
      ('全部车外灰斑率 ↓','outside_gray','.3f'),('跨相机通过数 ↑','good','d')]
    q=table(columns,[[label]+[format(m[n][key],spec)+('%' if 'gray' in key else ' / 242' if key=='good' else '')
          for n in names] for label,key,spec in specs],2)
    ids=sorted(m['V10']['actors'],key=lambda x:int(x[1:]))
    old,cur,om=m['G10'],m['V10'],m['Omni40']
    rows=[]
    for a in ids:
        body,around,n=cur['actors'][a]
        assert all(m[k]['actors'][a][2]==n for k in names)
        rows.append([a,n]+[f"{m[k]['actors'][a][j]:.5f}" for j in (0,1) for k in (names[0],names[1],names[-1])])
    actor=table(['车辆','观测','旧版 10K 车身','新版 10K 车身','OmniRe 车身','旧版 10K 周边','新版 10K 周边','OmniRe 周边'],rows)
    cameras=table(['车旁灰斑率',*columns[1:]],[[label]+[f"{m[k]['cameras'][cam]['gray_pct']:.3f}%" for k in names]
        for label,cam in [('左前','CAM_FRONT_LEFT'),('正前','CAM_FRONT'),('右前','CAM_FRONT_RIGHT')]],2)
    def wins(ref,j):return sum(cur['actors'][a][j]<ref['actors'][a][j] for a in ids)
    compare=(f"相较于旧版 10K，新版 10K 有 {wins(old,0)} 辆车的车身 LPIPS 降低，{wins(old,1)} 辆车的周边 LPIPS 降低。"
             f"相较于 OmniRe，两个口径分别有 {wins(om,0)} 辆和 {wins(om,1)} 辆占优。")
    confidence=data['paired']['G10']
    for key,label in [('target_lpips','车身'),('context_lpips','周边')]:
        item=confidence[key];lo,hi=item['blocks']['10']['p95']
        compare+=f" {label} LPIPS 变化为 {item['delta']:+.5f}，按连续 10 个时刻分块重采样的 95% 区间为 [{lo:+.5f}, {hi:+.5f}]。"
    geom,bycar,gray=visibility(g)
    edits=(f"14 辆车共 83 个观测，分别渲染原景、删除、左移和右移，共 332 组。"
          f"删除后目标贡献全部归零。横移 0.75 米，最大坐标分量误差 {ed['max_xyz_error']*1000:.4f} 毫米。")
    def tile(label,k,n):
        val=cur[k];delta=val-old[k]
        unit='%' if k=='gray' else ''
        return f'<div class="card">{label}<strong>{val:.{n}f}{unit}</strong><small>旧版 10K　{old[k]:.{n}f}{unit}　→　{delta:+.{n}f}'+(' 个百分点' if k=='gray' else '')+'</small></div>'
    cards=tile('车辆 LPIPS ↓','body',5)+tile('车辆及周围 LPIPS ↓','context',5)+tile('车旁灰斑率 ↓','gray',3)
    p=pr['totals'];delc=p['delete']['counts'];move=p['shift']['counts']
    hits=table(['编辑后有参考颜色的位置','删除车辆','左右横移合计'],[
        [label]+[pct(x[hit],x[den]) for x in (delc,move)] for label,hit,den in [
        ('被选为待修','tested','referenced'),('大误差中被选为待修','large_hit','large'),
        ('灰斑中被选为待修','flat_gray_hit','flat_gray'),('接近参考色却被选中','accurate_hit','accurate'),
        ('待修像素中接近参考色','accurate_hit','tested')]])
    def line(label,op,field):
        count=p[op]['counts']['tested' if field=='masked_mae' else 'referenced']
        return [label,f'{count:,}']+[fmt(p[op][field][k]) for k in ('raw','soft','blank')]
    pair=table(['对照范围','射线数','保留原图','置信度融合','完全留空后估计'],[
        line('删除 · 全部可核对位置','delete','all_mae'),line('删除 · 仅待修位置','delete','masked_mae'),
        line('横移 · 全部可核对位置','shift','all_mae'),line('横移 · 仅待修位置','shift','masked_mae')])
    c=data['formal'];s=data['probe'];spec=data['inputs'];st=data['stages']
    assert spec['parent'] is None and spec['initialize_at']==0 and spec['enabled_from_step']==1
    assert c['views']==597 and c['updates']==10000 and c['sample_sha256']==data['baseline_sample_sha256']
    def total(key):return sum(t[key] for t in st)
    peak=max(x['peak_mib'] for x in c['stages'].values())
    au=table(['阶段','规模','记录'],[
        ['初始状态','第 0 步，无父断点','与旧版 10K 初始化摘要一致，重新分配 120,441 个静态点'],
        ['独立短测',f"{s['updates']:,} 步",f"GPU 训练 {s['cuda_seconds']/60:.1f} 分钟，预览 18 张"],
        ['短测重放',f"{s['replay_updates']} 步",f"另计 {s['replay_cuda_seconds']:.1f} 秒，最大损失差 {s['stages']['replay']['max_abs_loss_error']:.2e}"],
        ['正式训练','10,000 步',f"GPU 训练 {c['cuda_seconds']/60:.1f} 分钟，显存峰值 {peak/1024:.2f} GiB"],
        ['RGB 分辨率','第 500 步升至 960 × 640','几何保持 480 × 320'],
        ['可见性约束',f"{total('visibility_steps'):,} 步执行",f"车身损失非零 {total('positive_nonzero'):,} 步，外部约束非零 {total('negative_nonzero'):,} 步"],
        ['车辆局部位置',f"{total('local_center_nonzero'):,} 步有更新信号",f"共 {total('no_witness'):,} 步无有效背景证据"],
        ['采样一致性','全部 10,000 步','新旧两版采样序列摘要一致'],
        ['验收断点','10K 冻结','原景、删除及横移渲染均无训练更新']])
    src=(H/'template.html').read_text(encoding='utf8')
    script=(BASE/'viewer.js').read_text(encoding='utf8').replace('@@gallery@@',json.dumps(data['cards']))
    fields=dict(geom=geom,bycar=bycar,gray=gray,cards=cards,quality=q,actor=actor,cameras=cameras,compare=compare,edits=edits,hits=hits,
                pair=pair,audit=au,digest=pr['checkpoint'],script=script,**read(H/'notes.json'))
    for k,v in fields.items():
        assert src.count('@@'+k+'@@')==1,k
        src=src.replace('@@'+k+'@@',v)
    assert '@@' not in src
    (H/'report.html').write_bytes((src.rstrip()+'\n').encode())
    print('REPORT_PASS',sha(H/'report.html'))
if __name__=='__main__':report()
