"""Illustrative native RGB and sparse overlays. Selection is diagnostic, never a score sample."""
import sys,os,io
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'s1_vehicle_full_20261230')]
from laser import *
import full_eval as e
from PIL import Image
OUT=M/'review'
CASES=[
 (154,0,[156,130,332,284],[20,9,19,23],'a20 · 三车重叠','黑色皮卡在中间，白色 Mazda 在前，工程车从后方经过。旧评测把重叠区域交给了 a20。'),
 (127,0,[150,148,342,316],[20,9],'a9 · 前后遮挡','近车 a9 与远车 a20 的三维框距离相差约 8.5 米。旧投影把二者部分重叠区域给了后车。'),
 (173,0,[10,110,170,250],[25,19,23,1],'a25 · 矩形误标','a25 位于更远处。旧评测的矩形覆盖近处工程车，正前训练在这里没有 a25 标签。'),
 (161,0,[92,108,252,248],[22,19,23,20],'a22 · 远近串号','a22 位于工程车之后。两者在画面中重叠，旧投影在驾驶室一带留下矩形块。'),
 (163,0,[96,104,256,244],[23,19,22,20],'a23 · 上装','原始轨迹把工程车上装与车体记成两部分。a23 的分数会受 a19 与背景影响。'),
 (198,1,[162,82,386,278],[23,19],'a23 · 左前视','侧向训练与评测共用身份来源。上装被车辆语义过滤，部分车身反而被计入上装。'),
 (129,2,[0,166,112,264],[2,7],'a2 · 右前视串号','左边缘的远处车辆 a2 和近处皮卡 a7 上下相邻。原训练把 a2 的 30 个可见回波中的 28 个归给了 a7。'),
 (67,0,[159,129,287,241],[12,20,13],'a12 · 横穿车辆','灰色轿车驶经皮卡前方，原评测对轿车的覆盖明显偏窄。'),
 (97,0,[262,126,454,294],[13,7,3],'a13 · 皮卡重叠','原掩膜把部分近车 a7 计入远处的 a13。比较旧评测和真实训练的差异。'),
 (79,0,[320,180,480,320],[3,7,20],'a3 · 已补标黑车','这里的训练列是全量 10K 实际使用的标签。早期正前标签的缺失与补入范围见黑车诊断页。')]
def runs(a):
    out=[];b=a.ravel().astype('i')
    boundary=np.flatnonzero(np.diff(b))+1
    for x,y in zip(np.r_[0,boundary],np.r_[boundary,len(b)]):
        if b[x] in ACT:out.extend([int(x),int(y-x),int(b[x])-1])
    rebuilt=np.zeros_like(b)
    for x,n,t in np.array(out).reshape(-1,3):rebuilt[x:x+n]=t+1
    assert np.array_equal(rebuilt,np.where(np.isin(b,ACT),b,0))
    return out
def build():
    scene=e.scene();rows=[]
    dest=OUT/'cases';dest.mkdir(exist_ok=True,parents=True)
    for i,k,xy,tags,title,hint in CASES:
        cam=CAMS[k];v=scene['rows'][i,cam]
        raw=e.gt_at(scene,(i,cam))
        x,y,r,b=xy;sl=np.s_[y:b,x:r]
        f=dest/f'{i:03}_{k}.webp'
        cut=raw[y*2:b*2,x*2:r*2]
        if not f.exists():
            buf=io.BytesIO()
            Image.fromarray(cut).save(buf,format='WEBP',lossless=True,method=4)
            with f.open('xb') as out:out.write(buf.getvalue())
        assert np.array_equal(np.array(Image.open(f)),cut)
        filename=f'{i:03}_{cam}.npz'
        ev=labels(v)[0]
        with np.load(M/'fusion'/filename,allow_pickle=False) as q:train,fused=q['rectified'],q['fusion']
        with np.load(M/'sides'/filename,allow_pickle=False) as q:side=q['sides']
        z=np.load(path(i,k),allow_pickle=False)
        xx,yy,owner=z['ev_x'].astype('i'),z['ev_y'].astype('i'),z['ev_track']
        m=(xx>=x)&(xx<r)&(yy>=y)&(yy<b)&np.isin(owner,ACT)
        encoded=np.column_stack([(yy[m]-y)*(r-x)+xx[m]-x,owner[m]-1]).ravel().tolist()
        views=[ev,train,fused,side]
        palette=sorted({int(i)-1 for v in views for i in np.unique(v[sl]) if i in ACT}|set(tags))
        out=dict(raw=i,cam=k,xy=xy,ids=tags+[v for v in palette if v not in tags],name=title,note=hint,image='cases/'+f.name,
             layers=[runs(g[sl]) for g in views],returns=encoded,sha=sha(f))
        rows.append(out)
        print(i,cam,f.stat().st_size,'samples',len(encoded)//2,flush=True)
    save(M/'examples.json',rows)
    print('PASS',sha(M/'examples.json'),(M/'examples.json').stat().st_size)
if __name__=='__main__':build()
