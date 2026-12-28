"""Full physical 960x640 scores. No fitted response or color warp."""
import contract5 as k
k.single()
import sys
sys.path.insert(0,str(k.B6))
from hires_color import vis,lp,n,cv2,np,torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)
def main(a):
    pair=k.arms(a)
    assert not torch.cuda.is_available()
    views=n.cap.views()
    net=vis.network()
    raw_ref={(v['raw'],v['camera']):v['lpips_raw'] for v in k.read(k.B6/'records/hires_color.json')['views']}
    entries=[];objects=[]
    for i,c in k.STAGES:
        row=views[i,c]
        gt,valid=n.gt_for(row)
        ims=[p.rgb(i,c)[:,:,::-1].copy() for p in pair]
        r,tiny=n.measure(row,gt,valid,ims)
        r['lpips']=lp(net,[gt,*ims],valid)
        if a.mode=='check':
            np.testing.assert_allclose(r['lpips'],raw_ref[i,c],rtol=0.,atol=2.e-5)
        entries.append(r)
        objects.extend(tiny)
        if len(entries)%30==0:print('photo',a.mode,len(entries),flush=True)
    assert len(entries)==117 and len(objects)==44 and not torch.cuda.is_initialized()
    summary=n.summarize(entries,objects)
    for camera,item in summary.items():
        item['lpips']=n.paired([x for x in entries if camera in ('all',x['camera'])],'lpips')
    record=k.header(a,pair,__file__)
    record.update(views=entries,summary=summary,small_objects=objects,weights=vis.WEIGHTS,
        protocol=['Physical 960x640 raw RGB with common validity mask. SSIM on luminance. LPIPS Alex v0.1, invalid RGB set to 128.',
                  'View-weighted averages. Paired deltas use trial minus control and 10-timestamp block bootstrap.'])
    print('ALL',{q:summary['all'][q]['mean'] for q in ('psnr','ssim_y','lpips')},flush=True)
    k.output(a,'photo',record)
if __name__=='__main__':main(k.cli())

