"""Link the previous frozen predictions, the reviewed crops and the causal hypotheses."""
from panel import *
def main():
    records=HERE/'records'
    get=lambda k:read(records/(k+'.json'))
    panel,routing,road=get('panel'),get('routing')['groups'],get('road')['groups']
    for k in ('panel','transfer','sampling','routing','seed','road','loss'):
        file={'seed':'seed_color','road':'road_probe','loss':'loss_check'}.get(k,k)
        assert get(k)['source']==sha(HERE/(file+'.py'))
    assert get('loss')['static_init']['black']==get('seed')['ordinary']
    assert get('loss')['all_masks_verified']==320
    assert get('loss')['old_zero_inside'] and get('loss')['unchanged_outside']
    assert len(get('budget')['checkpoints'])==2
    for q in get('sheets'):assert sha(Y/'road_figures'/q['file'])==q['sha256']
    assert len(get('sheets'))==6
    vals=read(D/'quality.json')
    assert sha(D/'quality.json')==S['files']['quality.json']
    series={}
    for key,name in F['source']['cameras'].items():
        rows=[dict(raw=r['raw'],delta=r['psnr'][1]-r['psnr'][0],lpips=r['lpips'][1]-r['lpips'][0]) for r in vals if r['camera']==name]
        assert [r['raw'] for r in rows]==list(HELD)
        if key!='front':
            for label,seq in [('early',rows[:20]),('late',rows[20:])]:
                detail=routing[key+'_'+label]
                assert abs(detail['delta']-np.mean([r['delta'] for r in seq]))<1e-6
        series[key]=rows
    allm=routing['right_late']['metrics']['all'][1:]
    hit=road['right_held_late']['mse']
    frac=(hit[1]-hit[0])/(allm[1]-allm[0])
    assert .70<frac<.71
    left=panel['groups']['five_left']
    lfrac=(left['legacy']['static'][1]-left['omni']['static'][1])/(left['legacy']['total']-left['omni']['total'])
    V=g.D/'omni/runtime/vendor/drivestudio'
    sources=[B for B in [op.B/k for k in ('base_code/pair_render.py','code/models.py','engine/scene/waymo_loader2.py','base_code/train_pair.py','engine/scene/cameras.py','base_code/confidence.py','config_C.json')]]
    sources+=[g.S/'code'/k for k in ('prepare_masks.py','prepare_views.py','prepare_lidar.py')]
    sources+=[V/k for k in ('models/trainers/base.py','datasets/base/pixel_source.py','models/modules.py','models/nodes/rigid.py','datasets/driving_dataset.py','configs/omnire_extended_cam.yaml')]
    sources+=[g.D/'omni/legacy_deps/gpu_engine.py',g.A/'omni/render40.py']
    out=dict(series=series,late_right_road_contribution=float(frac),five_left_static_contribution=float(lfrac),
        sources={str(p):sha(p) for p in sources},modules={p.name:sha(p) for p in HERE.glob('*.py')},
        records={p.name:sha(p) for p in records.glob('*.json') if p.stem!='verified'},gpu=False,train_updates=0,
        geometry_note='CP reference is at the observed sensor site, not an independent vehicle surface. No training step and no arm promotion.')
    save(records/'verified.json',out)
    print('PASS',lfrac,frac)
    for k,seq in series.items():
        print(k,'PSNR extrema',min(seq,key=lambda s:s['delta']),max(seq,key=lambda s:s['delta']),'median',np.median([r['delta'] for r in seq]))
if __name__=='__main__':main()
