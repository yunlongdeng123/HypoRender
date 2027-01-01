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
def report():
    data=read(H/'results.json');pr=read(H/'pair.json')
    assert sha(H/'pair.json')==data['pairs'] and data['status']=='PASS' and not pr['generative']
    m=data['model'];ed=data['edits'];t=data['training'];c=t['formal'];s=t['smoke']['trial']
    assert data['latest']['checkpoint']==pr['checkpoint']==data['done']['checkpoint']
    assert ed['views']==83 and ed['actors']==14 and ed['delete_max']==0
    names=['G10','F20','F25','Omni40']
    columns=['项目','10K','20K','25K','OmniRe 40K']
    specs=[('车辆 LPIPS ↓','body','.5f'),('车辆及周围 LPIPS ↓','context','.5f'),('车辆 PSNR ↑','psnr','.2f'),
      ('车辆 SSIM ↑','ssim','.4f'),('持续运动车辆 LPIPS ↓','fast','.5f'),('左前困难组 LPIPS ↓','hard','.5f'),
      ('整图 LPIPS ↓','full','.5f'),('车外 PSNR ↑','outside','.2f'),('车旁灰斑率 ↓','gray','.3f'),
      ('全部车外灰斑率 ↓','outside_gray','.3f'),('跨相机通过数 ↑','good','d')]
    q=table(columns,[[label]+[format(m[n][key],spec)+('%' if 'gray' in key else ' / 242' if key=='good' else '')
          for n in names] for label,key,spec in specs],3)
    ids=sorted(m['F25']['actors'],key=lambda x:int(x[1:]))
    old,cur,om=m['F20'],m['F25'],m['Omni40']
    rows=[]
    for a in ids:
        body,around,n=cur['actors'][a]
        assert all(m[k]['actors'][a][2]==n for k in names)
        rows.append([a,n]+[f"{m[k]['actors'][a][j]:.5f}" for j in (0,1) for k in names[1:]])
    actor=table(['车辆','观测','20K 车身','25K 车身','OmniRe 车身','20K 周边','25K 周边','OmniRe 周边'],rows)
    cameras=table(['车旁灰斑率',*columns[1:]],[[label]+[f"{m[k]['cameras'][cam]['gray_pct']:.3f}%" for k in names]
        for label,cam in [('左前','CAM_FRONT_LEFT'),('正前','CAM_FRONT'),('右前','CAM_FRONT_RIGHT')]],3)
    def wins(ref,j):return sum(cur['actors'][a][j]<ref['actors'][a][j] for a in ids)
    compare=(f"相较于 20K，25K 有 {wins(old,0)} 辆车的车身 LPIPS 降低，{wins(old,1)} 辆车的周边 LPIPS 降低。"
             f"相较于 OmniRe，两个口径分别有 {wins(om,0)} 辆和 {wins(om,1)} 辆占优。")
    edits=(f"14 辆车共 83 个观测，分别渲染原景、删除、左移和右移，共 332 组。"
          f"删除后目标贡献全部归零。横移 0.75 米，最大坐标分量误差 {ed['max_xyz_error']*1000:.4f} 毫米。")
    def tile(label,k,n):
        val=cur[k];delta=val-old[k]
        unit='%' if k=='gray' else ''
        return f'<div class="card">{label}<strong>{val:.{n}f}{unit}</strong><small>20K　{old[k]:.{n}f}{unit}　→　{delta:+.{n}f}'+(' 个百分点' if k=='gray' else '')+'</small></div>'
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
    au=table(['阶段','步数或规模','记录'],[
        ['冻结前缀','1 – 20,000','原始完整权重的 SHA-256 已核对'],
        ['已落盘续训','20,001 – 21,000','沿用原始训练记录'],
        ['旧队列未落盘','710 步',f"已排除，旧计算耗时 {t['prior']['excluded_cuda_seconds']/60:.1f} 分钟"],
        ['独立短测','460 步',f"GPU 训练 {s['cuda_seconds']/60:.1f} 分钟，恢复后另评 18 张图"],
        ['本轮正式续训','21,001 – 25,000',f"GPU 训练 {c['cuda_seconds']/60:.1f} 分钟，显存峰值 {c['peak_mib']/1024:.2f} GiB"],
        ['正式状态恢复',f"{t['restore']['tensors']} 个张量与 {t['restore']['arrays']} 个数组",'逐项一致'],
        ['新增 5,000 步合计','不含短测与重复计算',f"GPU 训练 {t['added_after_20k_cuda_seconds']/60:.1f} 分钟"],
        ['最终原景','597 张 · 960 × 640','16 个车辆节点，零优化步骤']])
    src=(H/'template.html').read_text(encoding='utf8')
    script=(H/'viewer.js').read_text(encoding='utf8').replace('@@gallery@@',json.dumps(data['cards']))
    fields=dict(cards=cards,quality=q,actor=actor,cameras=cameras,compare=compare,edits=edits,hits=hits,
                pair=pair,audit=au,digest=pr['checkpoint'],script=script,**read(H/'notes.json'))
    for k,v in fields.items():
        assert src.count('@@'+k+'@@')==1,k
        src=src.replace('@@'+k+'@@',v)
    assert '@@' not in src
    (H/'report.html').write_bytes((src.rstrip()+'\n').encode())
    print('REPORT_PASS',sha(H/'report.html'))
if __name__=='__main__':report()
