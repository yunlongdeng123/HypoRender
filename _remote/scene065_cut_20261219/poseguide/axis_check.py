"""A second shape diagnostic. Test input and generated vehicle yaw cues at the
plate and roof. We never identify characters. This proxy is not a degree estimate.
"""
from guide import *
def axis(im):
    lamps=centers(im)
    if lamps.shape!=(2,2):return None
    gap=np.ptp(lamps[:,0])
    cx,cy=lamps.mean(0)
    aperture=np.max(np.abs(im.astype('int')-127),axis=2)>27
    n,cc,stats,_=cv2.connectedComponentsWithStats(aperture.astype('uint8'))
    label=1+np.argmax(stats[1:,4])
    x,y,w,h,_=stats[label]
    # Top band of the visible roof between one tenth and one quarter of the
    # distance from vehicle top to rear lights. Use midpoint, not brightest pixel.
    roi=cc[int(y+.10*(cy-y)):int(y+.25*(cy-y)),:]==label
    first=roi.argmax(1)
    last=(W-1)-roi[:,::-1].argmax(1)
    roof=float(np.median(.5*(first+last)))
    xx,yy=np.meshgrid(np.arange(W),np.arange(H))
    support=(abs(xx-cx)<=.18*gap)&(yy>=cy+.03*gap)&(yy<cy+.17*gap)&(cc==label)
    luma=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('float32')
    if support.sum()<50:return
    cutoff=np.percentile(luma[support],70)
    bright=np.percentile(luma[support],95)
    dim=np.percentile(luma[support],15)
    if bright<115 or bright-dim<22:return None
    signal=support*np.maximum(luma-cutoff,0)
    if signal.sum()<120:return
    plate=float(np.sum(xx*signal)/signal.sum())
    return dict(roof=round(roof,2),plate=round(plate,2),lateral_skew=round(float((plate-roof)/w),4),width=int(w),brightness=round(float(bright),2))


def compare(base,trial):
    if trial is None or base is None:return None
    return round(abs(base['lateral_skew']-trial['lateral_skew']),4)

def test(folder,raws,z,ref,auxiliary):
    out=[]
    for i in raws:
        t=load_target(i,z,auxiliary)
        t.target()
        fixed=axis(ref.img)
        baseline=axis(t.img)
        refpath=folder/f'raw{i:03d}.png'
        metadata=read(refpath.with_suffix('.json'))
        assert metadata['raw']==i and metadata['accepted'] and sha(refpath)==metadata['reference_sha256']
        aligned=axis(q.load_image(refpath))
        row=dict(raw=i,bearing_deg=round(t.azim,5),rendered=baseline,transported=aligned,
                 original_skew_mae=compare(baseline,fixed),transported_skew_mae=compare(baseline,aligned))
        if not auxiliary:
            row['archived_predictions']={}
            for method in ('fixed','pe','anchor'):
                pred=J/f'fullq/{method}/groups/C/a17/raw{i:03d}.png'
                assert sha(pred)==next(r['prediction_sha256'] for r in read(J/f'fullq/{method}/summary.json')['outputs'] if r['raw']==i)
                measured=axis(q.load_image(pred))
                row['archived_predictions'][method]=dict(geometry=measured,skew_mae=compare(baseline,measured))
        out.append(row)
    valid=[r for r in out if r['original_skew_mae'] is not None and r['transported_skew_mae'] is not None]
    assert len(valid)==(4 if auxiliary else 3)
    return dict(records=out,comparable=len(valid),reduced=sum(r['original_skew_mae']>r['transported_skew_mae'] for r in valid),
                fixed_reference_mae=round(float(np.mean([r['original_skew_mae'] for r in valid])),5),
                pose_reference_mae=round(float(np.mean([r['transported_skew_mae'] for r in valid])),5))

if __name__=='__main__':
    z=height()
    ref=load_reference(z)
    data=dict(method='Horizontal coordinate of the bright plate region minus roof silhouette centre, divided by visible object width. Positive indicates rightward displacement, not a yaw estimate.',
              limits='Requires both visible tail lamps and a high-contrast region. Null when insufficient. Light coordinates define the search area but plate and roof centres are not fitted in guide.py.',
              guide_sha256=sha(D/'guide.py'),script_sha256=sha(Path(__file__)),
              fixed=axis(ref.img),primary=test(D/'refs',SAMPLES,z,ref,False),auxiliary=test(D/'aux',(10,28,35,45),z,ref,True))
    q.save(D/'axis_check.json',data)
    for key in ['primary','auxiliary']:
        group=data[key]
        print(key,group['reduced'],group['comparable'],group['fixed_reference_mae'],group['pose_reference_mae'])
        for row in group['records']:print(row['raw'],row['original_skew_mae'],row['transported_skew_mae'])

