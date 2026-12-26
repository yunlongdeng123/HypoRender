"""Verify the native 5K source, freeze two RGB8 response candidates, and audit train MSE after LUT quantization."""
from fit_color import *
def run():
    spec=HOME/'native/complete.json'
    rec=read(spec)
    assert rec['checkpoint']=='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
    assert rec['updates']==0 and len(rec['views'])==597
    assert rec['source']==sha(K.parent/'native.py')
    p=spec.parent/'pred'
    rows={(r['raw'],r['camera']):r for r in rec['views'] if r['raw'] in train}
    assert len(rows)==480
    for i in train:
        for c in CAMS:
            key=f'{i:03}_{c}'
            v=rows[i,c]
            assert v['name']==key and sha(p/(key+'.png'))==v['rgb'] and v['replay'] is None
    d=fit(p)
    d.update(script=sha(Path(__file__)),native_manifest=sha(spec),base_checkpoint=rec['checkpoint'])
    controls={}
    for k,c in enumerate(CAMS):
        values=[]
        for i in train:
            v=bench.png(p/f'{i:03}_{c}.png')
            gt=real(i,c).astype('f')
            preds=[v]+[apply(v,w[k]) for w in d['models'].values()]
            values.append([np.mean((q-gt)**2,dtype=float) for q in preds])
        a=np.asarray(values)
        controls[c]=dict(mse_rgb8=a.mean(0).tolist(),psnr_rgb8=(-10*np.log10(a/255**2)).mean(0).tolist())
    d['train_whole_frame_quantized']=controls
    save(K/'fit_native.json',d)
    print(d['models'],d['train_paired_mse'],d['train_image_mse_delta'],controls)
if __name__=='__main__':run()
