"""Score the same 377 exact instances at every native Z checkpoint. CPU only."""
from quality import *
def run():
    assert not torch.cuda.is_initialized()
    old_rows=read(here/'quality.json')
    assert old_rows['order']==['A','P05','Z25','Omni']
    points=[10000,15000,20000]
    views=n.cap.views()
    gt_sha=read(RGB/'manifest.json')
    paths=[z.J/f'scale_z/{t}/eval' for t in points]
    specs=[read(folder/'manifest.json') for folder in paths]
    for t,m in zip(points,specs):
        assert m['checkpoint']==read(here/f'track_{t}.json')['checkpoint']
        assert len(m['files'])==117
    net=vis.network()
    records=[];frozen={a['key']:a for a in old_rows['rows']}
    selected=['a17_044_F','a17_049_R','a3_084_F','a3_079_R','a7_154_F','a9_119_F']
    entries=[]
    previous={e['key']:e for e in old_rows['examples']}
    for i,c in sh.EXPECTED:
        row=views[i,c];gt,valid=n.gt_for(row);name=sh.view_name(i,c)
        assert hashlib.sha256(gt.tobytes()).hexdigest()==gt_sha['holdout/physical/'+name[:-4]+'.u8']
        for k in ['instance','semantic','valid']:assert sha(row[k])==row['input_sha256'][k]
        labels=cv2.imread(row['instance'],-1);sem=np.load(row['semantic'],allow_pickle=False)
        valid0=cv2.imread(row['valid'],0)>0
        assert np.array_equal(valid[::2,::2],valid0)
        refs=[im(p/name,m['files'][name]['native']) for p,m in zip(paths,specs)]
        for r in old_rows['rows']:
            if i!=r['raw'] or cams[c]!=r['camera']:continue
            t=int(r['actor'][1:])+1
            mask=(labels==t)&(sem>=13)&(sem<=18)&valid0
            assert mask.sum()>=128
            mask=mask.repeat(2,0).repeat(2,1)&valid
            part,cut=evaluate(gt,refs,mask,valid,net)
            assert all(part[k]==r[k] for k in ('xyxy','n','inner','band','outer'))
            result={k:r[k] for k in ['raw','key','actor','camera']}
            for k in ('crop_lpips','mae','psnr','ssim','detail','edge','core','ring','crop_psnr','crop_ssim'):
                result[k]=[r[k][0],*part[k],*r[k][2:]]
            records.append(result)
            key=r['key']
            if key in selected:
                e=previous[key];s=im(F/e['file'],e['sha'])
                real,a,_,last,omni=np.split(s,5,axis=1)
                assert np.array_equal(real,cut[0])
                out=F/('stages_'+e['file'])
                img=np.concatenate([real,a,*cut[1:],last,omni],axis=1)[:,:,::-1]
                if not out.exists():assert cv2.imwrite(str(out),img)
                assert np.array_equal(cv2.imread(str(out)),img)
                entries.append(dict(file=out.name,key=key,bytes=out.stat().st_size,sha=sha(out)))
    assert len(entries)==len(selected) and len(frozen)==len(records)==377
    assert list(frozen)==[r['key'] for r in records]
    order=['Z05','Z10','Z15','Z20','Z25','Omni']
    summary=summarize(records,order)
    assert not torch.cuda.is_initialized()
    for k in ('all','actor_mean','a17','a3','a7','a9'):
        print(k,summary[k]['crop_lpips']['means'],summary[k]['psnr']['means'])
    save(here/'stages.json',dict(source=sha(__file__),scorer=sha(here/'quality.py'),anchors=sha(here/'quality.json'),
        order=order,examples=entries,records=records,summary=summary,manifests=[sha(p/'manifest.json') for p in paths],
        protocol='One original Z training trajectory. Additional native 10/15/20K 960x640 outputs; 5/25K and OmniRe anchors reused from quality.json. Exact crop coordinates, masks, scores, weights, observation order and colors shared. No P05 extrapolation.'))
if __name__=='__main__':run()
