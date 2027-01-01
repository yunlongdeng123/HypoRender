"""Build camera-synchronous diagnostic movies and dense metric receipts on CPU."""
import os,sys,subprocess,math,shutil,time,json
from pathlib import Path
H=Path(__file__).resolve().parent
cpus=sorted(os.sched_getaffinity(0))
G=H.parent/'s1_geometry_20261231'
sys.path.insert(0,str(G))
import score_scan as sc
from score_scan import np,e,cv2
N=sc.ROOT
D=N/'review20/health20'
files=['front','left','right']
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
def space():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    n=min(shutil.disk_usage(p).free for p in ('/',D))
    assert n>11_000_000_000
    return n
def dump(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
def read_np(p,h):
    assert e.sha(p)==h,p
    with np.load(p,allow_pickle=False) as z:return dict(z)
def rate(a,n):return round(float(a/n),7) if n else None
def up(a):return cv2.resize(a,(960,640),interpolation=cv2.INTER_NEAREST)
def mask(a):return up(a.astype('B')).astype(bool)
def color(t,lut):
    return cv2.applyColorMap(t,lut)[:,:,::-1]
def heatspot(values,valid=None):
    # Densest 48x48 window on the native grid, independent of camera.
    if valid is not None:values=values*valid
    areas=cv2.resize(values.astype('f'),(120,80),interpolation=cv2.INTER_AREA)
    q=cv2.boxFilter(areas,-1,(6,6),borderType=cv2.BORDER_CONSTANT)
    a,b,_,(x,y)=cv2.minMaxLoc(q)
    return [round(x/120,5),round(y/80,5)] if b>0 else [.5,.5]
def context():
    r=e.read(D/'layers.json')
    assert r['updates']==0 and r['exact_rgb']==len(r['files'])==597 and r['source']==e.sha(H/'capture20.py')
    summary=e.read(N/'review20/score/summary.json')
    pins=summary['provenance']['contract']['manifests']
    assert r['manifest']==pins['F20'] and r['checkpoint']==summary['provenance']['contract']['checkpoint']
    scene=sc.photo.check_inputs()
    src={}
    for label,p in [('F20',N/'F20'),('Omni40',e.WORK/'Omni40')]:
        assert e.sha(p/'manifest.json')==pins[label]
        src[label]=p,e.read(p/'manifest.json')['files']
    beam=e.read(N/'cover/manifest.json')['files']
    palette=np.zeros((256,3),'B')
    for j,v in enumerate(r['actors']):
        palette[v]=cv2.cvtColor(np.array([[[int(180*((j*.618+.47)%1)),188,253]]],'B'),cv2.COLOR_HSV2RGB)[0,0]
    return r,scene,src,beam,palette
def neighbors(scene,key):
    rec=scene['index'][key]
    ids=read_np(sc.photo.MASK/rec['file'],rec['sha256'])['physical']
    outside=(ids==0)|(ids==255)
    d=cv2.distanceTransform(outside.astype('B'),cv2.DIST_L2,5)
    valid=scene['valid'][key[1]]
    ext=mask(outside)&valid
    core=cv2.erode(ids,np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    core=(core==ids)&(cv2.dilate(ids,np.ones((5,5),'B'))==ids)&~outside
    return ids,up(ids),mask(core)&valid,ext,up(d),valid
def temporal(row,gt,pred,valid,near,mem):
    def half(im):return cv2.resize(im,(480,320),interpolation=cv2.INTER_AREA)
    lum=cv2.cvtColor(half(gt),cv2.COLOR_RGB2GRAY)
    err=half(pred.astype('f')-gt.astype('f'))
    support=half(valid.astype('f'))>.99
    if mem:
        def flow(a,b):return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
        back=flow(lum,mem['lum'])
        y,x=np.mgrid[0:320,0:480]
        uv=back+np.dstack((x,y)).astype('f')
        def prev(im):return cv2.remap(im,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        delta=back+prev(flow(mem['lum'],lum))
        ok=support&(prev(mem['ok'].astype('f'))>.99)&((delta**2).sum(2)<1.5**2)
        diff=np.abs(err-prev(mem['err'])).mean(2)
        for name,reg in [('time',ok),('timeNear',ok&near[::2,::2])]:
            row[name+'N']=int(reg.sum())
            row[name]=rate(diff[reg].sum(dtype='d'),reg.sum())
            row['spots'][name]=heatspot(diff,reg)
    mem.update(lum=lum,err=err,ok=support)
def raster_metrics(ctx,i,k,mem):
    rec,scene,src,beam,palette=ctx
    key=(i,sc.CAMS[k]);f=f'{i:03}_{k}.npz'
    q=rec['files'][f];assert q['raw']==i and q['cam']==k
    a=read_np(D/'layers'/f,q['sha'])
    pics=sc.cv.frame(scene,src,key)
    gt,pred,other=[pics[x] for x in ['real','F20','Omni40']]
    assert q['rgb']==e.digest(pred.tobytes())
    ids,lab,core,ext,d,valid=neighbors(scene,key)
    alpha,dyn,lead,own,isolated=a['prob'].astype('f')
    Z=a['depth']
    assert Z.shape==alpha.shape==(640,960) and np.isfinite(Z).all()
    body=valid&~ext
    rim=body&~core
    near=ext&(d<=9); original=ext&(d<=6)
    unknown=near&(lab==255);clear=near&(lab==0)
    spill=ext&(dyn>=.5)
    miss=body&(own<.5)
    wrong=body&(a['owner']!=lab)&(lead>=.5)
    _,sae,flat,_=sc.bg.error(gt,pred)
    err=sae/3.
    omni=cv2.absdiff(gt,other).astype('f').mean(2)
    roadfile=f'rays_{i:03}.npz'
    rays=read_np(N/'cover'/roadfile,beam[roadfile])['hits']
    rays=rays[rays['cam']==k]
    if k==0:
        # The training front rays use distorted coordinates; project 3-D returns onto physical front.
        s=rolling[key];mat=np.array(s['c2w'])
        X=(rays['xyz'].astype('d')-mat[:3,3]/rec['scale'])@mat[:3,:3]
        v,w=np.array(s['v']),np.array(s['omega'])
        rate3=-v-np.cross(w,X)
        Q=X
        for _ in range(3):
            xx,yy=(Q[:,:2]/np.maximum(.05,Q[:,2:])).clip(-.65,.65).T
            k1,k2,p1,p2,k3=s['dist'];rr=xx*xx+yy*yy
            lens=xx+xx*rr*(k1+rr*(k2+rr*k3))+2*p1*xx*yy+p2*(rr+2*xx*xx)
            dt=s['wait']+s['duration']*(1-(lens*s['fx']+s['cx']+.5)/s['width']).clip(0,1)[:,None]
            Q=X+rate3*dt
        Q+=np.cross(w,v)*dt**2
        uv=Q@np.array(scene['rows'][key]['K']).T
        xx,yy=np.floor(uv[:,:2]/np.maximum(.05,uv[:,2:])).astype('i4').T
        on=(xx>=0)&(xx<480)&(yy>=0)&(yy<320)&(Q[:,2]>.5)
        pix=yy[on]*480+xx[on];zz=Q[on,2]
    else:pix=rays['pix'];zz=rays['depth']
    depthmap=np.full((320,480),np.inf,'f')
    np.minimum.at(depthmap.ravel(),pix,zz)
    ok=np.isfinite(depthmap)&ext[::2,::2]
    ry,rx=np.where(ok)
    def quad(z):
        return sum(z[2*ry+iy,2*rx+ix] for iy in [0,1] for ix in [0,1])*.25
    zd=depthmap[ok];az=quad((Z>0).astype('f'))
    covered=az>.99
    zpred=quad(Z)
    da=quad(dyn)
    close=near[::2,::2][ok]
    violation=covered&(da>=.5)&(zpred<zd-(.25+.015*zd))
    zerr=np.abs(zpred-zd)
    nearok=covered&close
    vnear=violation&close
    dots=np.zeros_like(Z)
    dots[ry[vnear]*2,rx[vnear]*2]=1
    row=dict(i=i,cam=k,spots={},actors={})
    for label,m in [('core',core),('full',body),('rim',rim)]:
        n=int(m.sum());row[label+'N']=n;row[label]=rate(own[m].sum(dtype='d'),n)
    for label,m,viol in [('spill',near,spill),('ambiguous',unknown,spill),('clear',clear,spill),
                         ('far',ext&(d>9),spill),('gray',original,flat),('missing',body,miss),('wrong',body,wrong)]:
        n=int(m.sum());n1=int((m&viol).sum())
        row[label+'N']=n;row[label+'Hits']=n1;row[label]=rate(n1,n)
    for name,area in [('all',ext),('close',original)]:
        g=flat&area
        row[name+'Gray']=dict(n=int(g.sum()),dynamic=float(dyn[g].sum(dtype='d')),
            static=float((alpha[g]-dyn[g]).sum(dtype='d')),env=float((1-alpha[g]).sum(dtype='d')),holes=int((g&(isolated<.5)).sum()))
    row.update(ray=rate(vnear.sum(),nearok.sum()),rayHits=int(vnear.sum()),rayN=int(nearok.sum()),
        rays=int(len(ry)),covered=int(covered.sum()),totalHits=int(violation.sum()),
        depth=round(float(np.median(zerr[covered])),4) if covered.any() else None,raySupport=int(close.sum()),
        rayMedian=round(float(np.median(zerr[vnear])),4) if vnear.any() else None,
        mae=round(float(err[valid].mean()),5),omni=round(float(omni[valid].mean()),5),
        nearMAE=rate(err[near].sum(dtype='d'),near.sum()),nearOmni=rate(omni[near].sum(dtype='d'),near.sum()))
    row['spots']=dict(spill=heatspot(spill&near),ray=heatspot(dots),gray=heatspot(original&flat),
        missing=heatspot(miss),wrong=heatspot(wrong),mae=heatspot(err,valid),gap=heatspot((err-omni).clip(min=0),near))
    temporal(row,gt,pred,valid,near,mem)
    def winner(y):
        return np.bincount(y,minlength=256)
    leaks=winner(a['owner'][near&spill]);errors=winner(lab[miss])
    per=winner(lab[body])
    perw=np.bincount(lab[body],weights=own[body],minlength=256)
    for code in rec['actors']:
        if per[code]+leaks[code]>0:
            row['actors'][str(code-1)]=[int(per[code]),round(float(perw[code]),3),int(errors[code]),int(leaks[code])]
    show=pred.copy()
    edge=np.zeros_like(body)
    for j in [0,1]:
        for shift in (-1,1):edge|=lab!=np.roll(lab,shift,j)
    show[edge&body]=[40,255,220]
    def tint(select,colour):
        show[select]=(.25*show[select]+.75*np.array(colour)).astype('B')
    tint(spill&(lab==255),[255,30,112]);tint(spill&(lab==0),[255,147,5]);tint(miss|wrong,[255,255,255])
    contribution=(palette[a['owner']]*dyn[:,:,None]).clip(0,255).astype('B')
    dep=color(np.rint(255*(1-np.log(Z.clip(2,100)/2)/math.log(50))).astype('B'),cv2.COLORMAP_TURBO)
    dep[Z<=0]=0
    heat=color(np.rint(np.clip(err*(255/64),0,255)).astype('B'),cv2.COLORMAP_INFERNO)
    for vis in [dep,contribution,show,heat]:vis[~valid]=0
    return row,np.vstack([np.hstack(b) for b in [(gt,pred,other),(a['static'],a['dynamic'],dep),(contribution,show,heat)]])

def main():
    global rolling
    k=int(sys.argv[1])
    assert k in range(3)
    test=sys.argv[2:]==['--test']
    assert test or len(sys.argv)==2
    os.sched_setaffinity(0,cpus[k*2:k*2+2] or cpus)
    print('start',k,space(),os.sched_getaffinity(0))
    ctx=context()
    rolling={(r['raw'],r['camera']):r for r in e.read(N/'rolling/rolling.json')['rows']}
    mem={}
    if test:
        for i in (78,79):
            row,img=raster_metrics(ctx,i,k,mem)
            print(i,img.shape,img.dtype,{f:row.get(f) for f in ['core','rim','full','mae','omni','ray','rays','gray','depth','timeNear']})
        return
    name=files[k]
    part=D/(name+'.part.mp4')
    final=D/(name+'.mp4')
    assert not final.exists()
    cmd=['ffmpeg','-hide_banner','-nostdin','-loglevel','error','-filter_threads','1','-f','rawvideo',
         '-pix_fmt','rgb24','-video_size','2880x1920','-framerate','10','-i','pipe:0','-an',
         '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709','-colorspace','bt709',
         '-color_trc','bt709','-color_primaries','bt709','-c:v','libx264','-pix_fmt','yuv420p',
         '-crf','16','-preset','veryfast','-threads','2','-g','5','-keyint_min','5','-sc_threshold','0',
         '-bf','0','-movflags','+faststart','-y',str(part)]
    rows=[];start=time.monotonic()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for i in range(199):
            row,img=raster_metrics(ctx,i,k,mem)
            assert img.shape==(1920,2880,3) and img.dtype==np.uint8
            rows.append(row);p.stdin.write(img.tobytes())
            if i%15==0 or i==198:print('encoded',name,i+1,round(time.monotonic()-start,1),space())
        p.stdin.close()
        assert not p.wait()
    q=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-select_streams','v:0',
       '-show_entries','stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,duration','-of','json',str(part)]))['streams'][0]
    assert (q['codec_name'],q['width'],q['height'],q['pix_fmt'],q['avg_frame_rate'],int(q['nb_frames']),float(q['duration']))==('h264',2880,1920,'yuv420p','10/1',199,19.9)
    res=dict(rows=rows,sha=e.sha(part),size=part.stat().st_size,meta=q,code=e.sha(H/'movies.py'),layers=e.sha(D/'layers.json'),
        origin=ctx[0]['checkpoint'],capture=ctx[0]['source'],scale=ctx[0]['scale'],actors=ctx[0]['actors'],manifest=ctx[0]['manifest'])
    dump(D/(name+'.json'),res)
    part.rename(final)
    print('DONE',name,res['size'],space())
if __name__=='__main__':main()
