"""Offline 597-view label regression and ten original camera crops.
Use hyporender-cpu/bin/python -IB mask_view.py --write | --verify.
"""
import sys,re,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mask_fields import *
assert sha(BASE/'viewer.py')=='fc49d62ffebd0e0f93bc66e689589f0448da2ca8e3f5eb0b3f68380d48b3f009'
import viewer as ui
OUT=DEST.parent/'review'
Q=HERE/'mask_quality.json'
assert sha(Q)=='878035365ae55ed8b9fb085d3d9626da17f374b054d88b1edb174b7e76f631ed'
quality=read(Q)
manifest=read(DEST/'manifest.json')
assert sha(DEST/'manifest.json')==quality['bindings']['mask']
assert sha(M/'examples.json')==ui.PINS[M/'examples.json']
assert sha(M/'laser/index.json')==ui.PINS[M/'laser/index.json']
def encode(flat):
    edges=np.flatnonzero(flat[1:]!=flat[:-1])+1
    start=np.r_[0,edges];end=np.r_[edges,len(flat)]
    use=flat[start]!=0
    runs=np.column_stack((start[use],(end-start)[use],flat[start[use]].astype(int)-1))
    runs[runs[:,2]==254,2]=-2
    back=np.zeros(len(flat),'B')
    for i,l,a in runs:back[i:i+l]=255 if a==-2 else a+1
    assert np.array_equal(flat,back)
    return runs.ravel().tolist()
def crops(write):
    src=read(M/'examples.json')
    order=[129,173,67,154,163,79,198,127,161,97]
    examples=[];checks=[]
    for v in sorted(src,key=lambda t:order.index(t['raw'])):
        i,k=v['raw'],v['cam']
        if i==79:v['note']='旧训练已包含手工补回的车身内部。新标签保留原生网格的全部 29 帧补丁，共 22,453 个像素。'
        if i==198:v['note']='工程车车体 a19 与上装 a23 共同行驶。检查旧侧前投影对两者的混淆及相邻扫描支持的区域。'
        if i==154:v['note']='黑色皮卡 a20、白色 Mazda a9 与工程车前后遮挡。观察三维框矩形和实际车身轮廓的错位。'
        x,y,r,b=v['xy'];w,h=r-x,b-y
        assert v['image']==f'cases/{i:03}_{k}.webp'
        image=M/'review'/v['image']
        assert sha(image)==v['sha']
        target=OUT/v['image']
        if write:write_once(target,image.read_bytes())
        assert sha(target)==v['sha']
        row=V[i,CAMS[k]]
        _,sem,valid,ev,side=tl.read_masks(row)
        before=remap(tl.front(i,tl.FULL,hashlib.sha256())[0]) if not k else side
        file=DEST/name(i,k)
        assert sha(file)==manifest['rows'][3*i+k]['sha256']
        with np.load(file,allow_pickle=False) as d:
            actual=remap(d['train']) if k==0 else d['train']
            physical=d['physical']
        p=la.path(i,k)
        assert sha(p)==IDX['files'][p.name]
        with np.load(p,allow_pickle=False) as q:
            X,Y,A=[q[z].astype(int) for z in ('ev_x','ev_y','ev_track')]
        good=(X>=x)&(X<r)&(Y>=y)&(Y<b)&OK[A]
        coords=(Y[good]-y)*w+X[good]-x
        a=A[good]-1
        assert len(np.unique(coords))==len(coords)
        assert np.column_stack([coords,a]).ravel().tolist()==v['returns']
        layers=[z[y:b,x:r].ravel() for z in (ev,before,actual,physical)]
        v['layers']=[encode(z) for z in layers]
        ids=set(int(n)-1 for z in layers for n in np.unique(z) if OK[n])|set(a.tolist())
        v['ids']+=sorted(ids-set(v['ids']))
        assert set(v['ids'])<=set(ui.COLORS)
        check=dict(primary=int(v['name'].split()[0][1:]),points=len(a),layers=[])
        assert check['primary'] in v['ids']
        for z in layers:
            check['layers'].append([[int((z==t+1).sum()),int((a==t).sum()),int((z[coords[a==t]]==t+1).sum())] for t in v['ids']])
        examples.append(v);checks.append(check)
    return examples,checks
def full():
    historical=[M/'observed/train_views.json',M/'observed/eval_views.json',M/'quality/train_core_views.json']
    hashes=['9ae4f414471bed59cf5c5b3ddf30b8362b9522d67f559e7a76276189c456ba21',
            '53ba060139fe2bd2cae1219192d59593176c8e78615d0e9b78939c8faa8c459b',
            '38fe71daa105891d41bce9700d56afa8d66ac78e27e4afb4c38b058f44d14cef']
    assert all(sha(f)==h for f,h in zip(historical,hashes))
    new=[DEST/n for n in ['train_views.json','physical_views.json','train_core_views.json','coverage.json']]
    assert all(sha(f)==quality['bindings'][f.name] for f in new)
    old,proj,old_core,tr,phy,core,coverage=map(read,historical+new)
    assert len(old)==len(proj)==len(tr)==len(phy)==len(coverage)==597
    data={}
    for index,a in enumerate(ACT):
        tag='a'+str(a-1);obs=[]
        for raw in range(199):
            for k in range(3):
                f=name(raw,k);key=f[:-4]
                b,p,c,n,z,d=(q[key].get(tag,{}) for q in (old,proj,old_core,tr,phy,core))
                assert b.get('n',0)==n.get('n',0) and p.get('n',0)==z.get('n',0)
                rec=coverage[f]['train']
                vals=[b.get('n',0),b.get('hit',0),n.get('hit',0),b.get('fp',0),n.get('fp',0),c.get('fp',0),
                    d.get('fp',0),p.get('n',0),p.get('hit',0),z.get('hit',0),rec['positive'][index],rec['core'][index]]
                if any(vals):obs.append([raw*3+k,*vals])
        t=np.array(obs).sum(0)
        assert t[3]==quality['grids']['train']['visible'][tag]['hit']
        assert t[10]==quality['grids']['physical']['visible'][tag]['hit']
        data[a-1]=obs
    return data
CSS="""
.metrics{display:grid;gap:8px;grid-template-columns:repeat(4,1fr);margin-bottom:18px}
.metric,.timeline{background:var(--panel);border:1px solid var(--stroke);padding:13px 16px;border-radius:10px}
.metric strong{display:block;font:600 clamp(16px,1.55vw,23px)/1.6 var(--mono);color:var(--aqua)}
.metric small{color:var(--dim);font-size:12px}
.timeline{margin:16px 0;padding:clamp(10px,1.5vw,22px)}
select{font:inherit;padding:5px 8px;color:inherit;border:1px solid #395066;border-radius:6px;background:#101923}
.heat{display:grid;grid-template-columns:repeat(199,minmax(0,1fr));gap:1px;background:#131c25;border-radius:4px;overflow:hidden;margin:8px 0}
.heat span{height:27px;cursor:pointer}
.heat span.selected{outline:1px solid white;outline-offset:-1px}
.heat span:hover{background:#fff!important}
#seek{width:100%}.tile{overflow:auto}.tile table{width:100%;border-collapse:collapse;min-width:640px;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
.tile td,.tile th{padding:8px 10px;text-align:right;border-bottom:1px solid var(--stroke)}
.tile th:first-child,.tile td:first-child{text-align:left}
.tile th{font-size:13px;font-weight:500;color:#a3b3c6}.tile b{color:var(--aqua)}
#chartnote{line-height:1.6;color:#c2ccda;font-size:13px;margin:8px 0}
.tracklabel{min-width:38px;color:var(--dim);font-size:13px}
.tracks{display:grid;grid-template-columns:auto 1fr;column-gap:10px;align-items:center;line-height:1}
.mode{display:flex;flex-wrap:wrap;gap:10px;font-size:13px;color:var(--dim)}
@media(max-width:780px){.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric{padding:9px}.heat{gap:0}.metric small{font-size:11px}.timeline .row{align-items:start}.timeline h2{font-size:16px}}
"""
TOP="""
<div class="metrics">
<div class="metric"><small>训练网格 · 可见回波命中率</small><strong>92.33% → 98.12%</strong><small>固定 1,397,128 个样本</small></div>
<div class="metric"><small>身份核心 · 外车回波</small><strong>2,438 → 69</strong><small>5 × 5 同身份邻域</small></div>
<div class="metric"><small>跨相机 · a2 串号</small><strong>2,180 → 0</strong><small>2,412 对共同可见回波</small></div>
<div class="metric"><small>分组图像锚点 · 正确像素</small><strong>+33,489</strong><small>错归 345 → 306，合并 a19 与 a23</small></div>
</div>"""
TIMELINE="""
<section class="timeline">
<div class="row"><h2>全序列 · 199 时刻 × 3 相机</h2><div class="pack"><label>车辆<select id="actor"></select></label>
<label>视角<select id="camera"><option value="-1">三目合计</option><option value="0">正前</option><option value="1">左前</option><option value="2">右前</option></select></label>
<span id="rawNow" class="eyebrow"></span></div></div>
<div id="chartnote"></div>
<div class="tracks"><div class="tracklabel">修复前</div><div id="beforeLine" class="heat"></div>
<div class="tracklabel">修复后</div><div id="afterLine" class="heat"></div>
<div></div><input type="range" id="seek" min="0" max="198" value="129" aria-label="选择原始时刻"></div>
<div class="row"><small>000</small><div class="mode"><span style="color:#68dcc5">■ 命中 ≥90%</span><span style="color:#efbb69">■ 50% 至 90%</span>
<span style="color:#fa887c">■ 低于 50%</span><span>□ 无可见回波</span></div><small>198</small></div>
<div class="tile"><table><thead><tr><th>统计范围</th><th>训练命中 / 支持</th><th>外车误入</th><th>核心误入</th><th>物理命中 / 支持</th><th>新标签 / 核心像素</th></tr></thead><tbody id="numbers"></tbody></table></div>
<p class="muted" style="margin-top:10px;font-size:13px">物理网格比较旧框投影与新矫正掩膜。训练网格比较加载器实际身份图。三目合计逐视图累加。</p></section>
<div class="flow" role="img" aria-label="车辆身份标注流程">
<div>三目原图 · 29 条轨迹</div><i>→</i><div>曝光对齐 · 相邻扫描</div><i>→</i><div>语义与遮挡核对</div><i>→</i><div>16 车身份图</div><i>→</i><div>同帧回波 · 独立图像锚点</div></div>
<footer><strong>免责声明</strong>页面展示训练输入与评测标签。回波仅覆盖可见表面，掩膜修正无法证明重训后的渲染质量已提升。a18 仅末帧有稀疏支持，训练网格 5 个、物理网格 6 个回波。</footer>
"""
JS=r"""
const data=@@ROWS@@;
let cur=2,cam=-1,time=129;
const at=(j)=>j%3===cam||cam===-1;
const ratio=(n,d)=>!d?'#2b394b':n/d>=.9?'#50c8b1':n/d>=.5?'#dca24a':'#df7069';
function selectTrace(id,k,i){
 cur=id;cam=k;time=i;
 $('actor').value=String(id);$('camera').value=String(k);$('seek').value=String(i);
 const totals=Array(12).fill(0),points=Array.from({length:199},()=>Array(12).fill(0));
 for(const [j,...m] of data[id]){
  if(!at(j))continue;
  const z=points[Math.floor(j/3)];
  m.forEach((v,t)=>{z[t]+=v;totals[t]+=v});
 }
 $('rawNow').textContent='raw '+String(i).padStart(3,'0');
 $('chartnote').textContent='a'+id+'　'+(cam<0?'三目合计':frames[cam])+'　'+(id===18?'远处短轨迹，仅末帧有稀疏支持。':'颜色表示可见回波中身份正确的比例。点选时间条查看逐帧计数。');
 for(const [key,j] of [['beforeLine',1],['afterLine',2]]){
   const el=$(key);el.replaceChildren();
   points.forEach((m,t)=>{
     const dot=create('span',i===t?'selected':'');dot.style.background=ratio(m[j],m[0]);
     dot.title='raw '+String(t).padStart(3,'0')+' · '+(m[0]?num(m[j])+' / '+num(m[0]):'无可见回波');
     dot.onclick=()=>selectTrace(id,cam,t);el.append(dot);
   });
 }
 const table=$('numbers');table.replaceChildren();
 const pair=(a,b,n)=>n>0?num(a)+' → '+num(b)+' / '+num(n):'—';
 function row(name,d){
   const tr=create('tr');
   for(const v of [name,pair(d[1],d[2],d[0]),num(d[3])+' → '+num(d[4]),num(d[5])+' → '+num(d[6]),pair(d[8],d[9],d[7]),num(d[10])+' / '+num(d[11])])tr.append(create('td','',v));
   table.append(tr);
 }
 row('当前帧',points[i]);row('全序列',totals);
}
for(const id of [25,12,20,23,2,3,1,7,9,10,11,13,17,18,19,22]){
 const opt=create('option','','a'+id);opt.value=String(id);$('actor').append(opt);
}
$('actor').onchange=()=>selectTrace(Number($('actor').value),cam,time);
$('camera').onchange=()=>selectTrace(cur,Number($('camera').value),time);
$('seek').oninput=()=>selectTrace(cur,cam,Number($('seek').value));
"""
TEST=r"""
for(const id of Object.keys(data)){
 for(let k=-1;k<3;k++){
  selectTrace(Number(id),k,198);
  assert.equal($('beforeLine').children.length,199);
  assert.equal($('afterLine').children.length,199);
  assert.equal($('numbers').children.length,2);
  $('beforeLine').children[79].onclick();
  assert.equal(time,79);
 }
}
assert.equal($('actor').children.length,16);
console.log('NODE_PASS all 16 tracks, 3 cameras + sum, all timestamps');
"""
def main(write):
    resources()
    if write:(OUT/'cases').mkdir(parents=True,exist_ok=True)
    examples,checks=crops(write)
    data=full()
    p=ui.PAGE
    def swap(x,y):
        nonlocal p
        assert p.count(x)==1,x
        p=p.replace(x,y)
    swap('viewer.py @@SHA@@','mask_view.py @@SHA@@')
    p=p.replace('车辆身份掩膜对照','车辆身份修复前后')
    swap('SCENE 065 &nbsp; / &nbsp; 车辆标注','SCENE 065 &nbsp; / &nbsp; 597 视图 · 16 辆车')
    swap('</style>',CSS+'</style>')
    swap('<nav id="nav"',TOP+'<nav id="nav"')
    swap('aria-label="候选掩膜"','aria-label="新标签网格"')
    swap('>三目融合<','>训练网格<')
    swap('>仅改两侧<','>物理网格<')
    swap('像素按 480 × 320 标注网格计。命中数以选中车辆在裁剪内的激光回波为准。','裁剪图统一矫正至 480 × 320，命中数按裁剪内回波统计。无色区可悬停查看是否忽略。')
    swap(p[p.index('<div class="flow"'):p.index('</main>')],TIMELINE)
    swap("const list=samples.map",JS.replace('@@ROWS@@',ui.packed(data))+"const list=samples.map")
    swap("['实拍','旧评测','训练标签','融合候选']","['实拍','旧投影','修复前','修复后']")
    swap("['原色','三维框 × 语义','全量 10K','未训练']","['原色','三维框 × 语义','旧训练标签','新训练标签']")
    swap("s.id=id;","s.id=id;selectTrace(id,-1,s.v.raw);")
    swap("conservative?'仅改两侧':'融合候选'","'修复后'")
    swap("conservative&&v.cam===0?'正前保留 · 未训练':'未训练'","conservative?'新物理标签':'新训练标签'")
    swap("t<0?'—':'a'+t","t===-2?'忽略':t<0?'—':'a'+t")
    swap("lab('评测',maps[0][ix]),lab('训练',maps[1][ix]),lab('候选',maps[current()[3]][ix])","lab('旧投影',maps[0][ix]),lab('修复前',maps[1][ix]),lab('修复后',maps[current()[3]][ix])")
    swap('@@DATA@@',ui.packed(examples))
    swap('@@SHA@@',sha(Path(__file__)))
    swap('@@RGB@@',ui.packed(ui.COLORS))
    assert '@@' not in p and '未训练' not in p and 'http://' not in p and 'https://' not in p
    ids=re.findall(r' id="([^"]+)"',p)
    assert len(set(ids))==len(ids)
    source=p.split('<script>')[1].split('</script>')[0]
    args='const input='+ui.packed(dict(ids=ids,examples=examples,checks=checks))+';\n'
    subprocess.run(['node','--v8-pool-size=1','-'],input=(args+ui.HARNESS+source+ui.TESTS+TEST).encode(),check=True)
    f=OUT/'identity.html'
    if write:write_once(f,p.encode())
    assert f.read_bytes()==p.encode()
    print('PASS',f,f.stat().st_size,sha(f),resources(),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    main(sys.argv[1]=='--write')
