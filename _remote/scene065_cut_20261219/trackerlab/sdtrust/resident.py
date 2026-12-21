"""Resident read-only 35K renderer. Reuse identical coordinate grids, skip optimizer state.
Private to this process. Direct access to the GPU and model stays on the worker.
"""
from render import *
from slot import slot
import gc,functools,traceback
def worker():
    dest=Path(sys.argv[1]).resolve()
    assert dest.parent==D/'state'
    dest.mkdir()
    import kornia
    orig=kornia.utils.create_meshgrid
    grid=functools.lru_cache(maxsize=12)(orig)
    kornia.utils.create_meshgrid=grid
    torch.cuda.set_per_process_memory_fraction(2496*2**20/torch.cuda.get_device_properties(0).total_memory)
    old=torch.optim.Optimizer.load_state_dict
    try:
        torch.optim.Optimizer.load_state_dict=lambda self,state_dict:None
        ctx=sensor.init()
    finally:
        torch.optim.Optimizer.load_state_dict=old
        kornia.utils.create_meshgrid=orig
    # Inference requests need only the joint raster. Drop duplicate layer buffers
    # after the same ordered merge, before allocating the second-moment channel.
    b=ctx.rt.b
    def joint(cam,aux,b=b):
        assert aux is False and not torch.is_grad_enabled()
        merged=ctx.rt.merge(*b.states(cam))
        rgb,f,z,a,_,_,_=b._pass(cam,merged)
        del merged
        env=b.env(cam.get_world_directions(False).permute(1,2,0)).permute(2,0,1)
        return dict(render=rgb+(1-a)*env,feature=f,depth=z,alpha=a)
    b.render=joint
    print('INIT',grid.cache_info(),torch.cuda.memory_allocated()/2**20,flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.set_per_process_memory_fraction(3550*2**20/torch.cuda.get_device_properties(0).total_memory)
    def save(key,val):
        p=dest/(key+'.json')
        temp=p.with_suffix('.tmp')
        temp.write_text(json.dumps(val,allow_nan=False))
        temp.replace(p)
    def run(reqs):
        outputs=[]
        for r in reqs:
            path=Path(r['out']).resolve()
            assert path.is_relative_to(J/'work'/'sdtrust') or path.is_relative_to(D/'state')
            slot()
            answer=sensor.render(ctx,r)
            torch.cuda.empty_cache()
            assert answer['camera_error']<3e-5 and answer['rig_error']<1e-8 and not answer['diffusion']
            outputs.append(dict(path=str(path),raw=r['raw'],sha=answer['receipt_sha256']))
        gc.collect();torch.cuda.empty_cache()
        return dict(outputs=outputs,peak=torch.cuda.max_memory_reserved()/2**20,idle=torch.cuda.memory_reserved()/2**20)
    refs=json.loads((D/'state/four.json').read_bytes())
    for r in refs:r['out']=str(dest/('raw%03d'%r['raw']))
    result=run(refs)
    for i,row in zip((0,10,25,50),result['outputs']):
        a=json.loads((Path(row['path'])/'sensor.json').read_bytes())
        previous=json.loads((J/'work/sd_live_native/base'/('raw%03d'%i)/'sensor.json').read_bytes())
        assert a['actors']==previous['actors'] and a['checkpoint']==previous['checkpoint']
        for k in a['views']:
            for field in ('rgb_sha256','owner_sha256','depth_sha256','K','T_map_camera'):
                assert a['views'][k][field]==previous['views'][k][field],(i,k,field)
    result.update(pid=os.getpid(),grids=grid.cache_info()._asdict(),validation='4x3 RGB depth ownership calibration exact')
    save('ready',result)
    print('READY',result,flush=True)
    # Only the owning queue submits requests; expire if disconnected.
    t=time.monotonic()
    while time.monotonic()-t<1500 and not (dest/'finish').exists():
        task=next((p for p in sorted(dest.glob('*.request')) if not p.with_suffix('.json').exists()),None)
        if task is None:time.sleep(.15);continue
        try:
            record=run(json.loads(task.read_bytes()))
            save(task.stem,record);print(task.stem,record['peak'],record['idle'],flush=True)
        except Exception:
            save(task.stem,dict(error=traceback.format_exc()))
            raise
        t=time.monotonic()
    save('exit',dict(idle_s=time.monotonic()-t,peak=torch.cuda.max_memory_reserved()/2**20))
if __name__=='__main__':worker()
