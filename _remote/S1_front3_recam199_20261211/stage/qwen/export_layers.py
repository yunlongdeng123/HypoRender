"""Read-only physical CAM_FRONT layers from the selected 35K S1 checkpoint."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, shutil, sys, time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'S1_front3_vehicle_box_only_20261210'
EXPECTED = '1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
REPRESENTATIVES = [0, 1, 56, 57, 119, 198]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');t.replace(p)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def arr(t): return t.detach().cpu().numpy().astype('f4',copy=False)
def rgb(a): return a.transpose(1,2,0)
def disp(a): return np.rint(np.clip(a,0,1)*255).astype('uint8')
def png(p,a): Image.fromarray(disp(a)).save(p,compress_level=3)

def release(bundle,cam,delete,parent):
    """Historical release semantics: remove A20 geometry, preserve parent lighting."""
    from gaussian_renderer import merge_kwargs
    s,d=bundle.states(cam,delete=delete);d=dict(d)
    tags=d['features'][:,4:4+len(bundle._qwen_tags)]
    d['mask']=d['mask'] & (tags.argmax(1)!=bundle._qwen_tags.index(21))
    r,f,z,a,_,_,_=bundle._pass(cam,merge_kwargs(s,d))
    return dict(render=r+(1-a)*parent['env_rgb'],alpha=a,feature=f,depth=z)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true');ap.add_argument('--replay',action='store_true');a=ap.parse_args()
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    selected=SOURCE/'extension40/selected.json';choice=read(selected);checkpoint=Path(choice['checkpoint'])
    assert choice['step']==35000 and choice['sha256']==EXPECTED and sha(checkpoint)==EXPECTED
    assert read(checkpoint.with_suffix('.pt.json'))['step']==35000
    sys.path.insert(0,str(SOURCE/'review'))
    screen=module('qwen_screen_geometry',SOURCE/'review/screen_geometry.py')
    audit=screen.load_pinned('qwen_attribute',screen.DIAG)
    standard=screen.load_pinned('qwen_standard',screen.STANDARD)
    frames=list(range(199)) if a.full else REPRESENTATIVES
    dest=HERE/('layers_replay' if a.replay else 'layers');dest.mkdir(parents=True,exist_ok=True)
    begun=time.monotonic();rows=[]
    with TemporaryDirectory(prefix='qwen35k-runtime-',dir=SOURCE/'tmp') as scratch:
        train,isolated,transform=audit.frozen_runtime(SOURCE,Path(scratch))
        setup=Path(scratch)/'setup';setup.mkdir()
        cli=SimpleNamespace(method='SH',phase='formal',output=str(setup),until=35000,resume=str(checkpoint),shared=False,min_seconds=0,shadow_geometry='R',shadow_objective='domain',evaluate_only=True,full_interface=False,checkpoint_only=True)
        with isolated: _,bundle,_,counters,_,restored,_=train.setup(cli,setup,write_restore_probe=False)
        assert restored==35000==counters['optimizer_updates'] and not counters['smoke']
        bundle.set_step(35000)
        for model in (bundle.static,bundle.dynamic): model.optimizer.state.clear()
        bundle._qwen_tags=[0,*train.ACTORS];tags=bundle._qwen_tags
        assert 10 in tags and 21 in tags
        queries={(r['raw'],r['camera']):r for r in read(SOURCE/'review/original_camera_queries.json')}
        with torch.no_grad():
            for raw in frames:
                folder=dest/f'{raw:03d}';mark=folder/'receipt.json'
                if mark.exists():
                    row=read(mark);assert row['checkpoint_sha256']==EXPECTED
                    assert all(sha(folder/k)==v for k,v in row['files'].items());rows.append(row);continue
                assert shutil.disk_usage(HERE).free>20*(1<<30),'Require20GiB reserve'
                folder.mkdir(parents=True,exist_ok=True)
                if (raw,'CAM_FRONT') in queries: cam,errors=standard.physical_camera(bundle,queries[raw,'CAM_FRONT'],transform)
                else: cam=bundle.scene.get_physical(raw,'CAM_FRONT');errors=None
                assert (cam.image_width,cam.image_height)==(480,320) and cam.raw==raw
                keep=bundle.render(cam,aux=False);deleted=bundle.render(cam,delete=10,aux=False)
                data={'environment_rgb':arr(keep['env_rgb'])}
                checks={}
                for key,p in [('joint',keep),('delete_a9',deleted),('delete_a20',release(bundle,cam,None,keep)),('delete_a9_a20',release(bundle,cam,10,deleted))]:
                    data.update({key+'_rgb':arr(p['render']),key+'_alpha':arr(p['alpha']),key+'_depth':arr(p['depth']/p['alpha'].clamp_min(1e-6)),key+'_visible_owners':arr(p['feature'][4:])})
                    closure=float(abs(data[key+'_visible_owners'].sum(0)-data[key+'_alpha'][0]).max());assert closure<1e-5
                    checks[key+'_owner_closure']=closure
                    if key in ('delete_a9','delete_a9_a20'): assert not np.any(data[key+'_visible_owners'][tags.index(10)])
                    if key in ('delete_a20','delete_a9_a20'): assert not np.any(data[key+'_visible_owners'][tags.index(21)])
                    png(folder/(key+'.png'),rgb(data[key+'_rgb']))
                for owner in tags:
                    layer=bundle.independent(cam,owner)
                    for k in ('rgb','alpha','depth'): data[f'owner{owner}_{k}']=arr(layer[k])
                static=rgb(data['owner0_rgb']+(1-data['owner0_alpha'])*data['environment_rgb'])
                png(folder/'static.png',static)
                alpha=data['owner21_alpha'][0]
                c=np.divide(rgb(data['owner21_rgb']),alpha[...,None],out=np.zeros((320,480,3),'f4'),where=alpha[...,None]>0)
                rgba=np.dstack([disp(c),disp(alpha)]);Image.fromarray(rgba).save(folder/'native_a20_rgba.png')
                # The original displayed model input is Lanczos1536x1024, not a local edit crop.
                with Image.open(folder/'static.png') as im: im.resize((1536,1024),Image.Resampling.LANCZOS).save(folder/'static_model.png')
                parts,recombined=bundle.contributions(cam);parts_d,recombined_d=bundle.contributions(cam,delete=10)
                checks['joint_RGB_closure']=float((sum(parts.values())-keep['render']).abs().max())
                checks['delete_a9_RGB_closure']=float((sum(parts_d.values())-deleted['render']).abs().max())
                assert max(checks.values())<1e-5
                assert all(np.isfinite(v).all() and v.dtype==np.float32 for v in data.values())
                archive=folder/'layers_float32.npz';np.savez_compressed(archive,**data)
                # Bind to the independently published selected35K physical-camera playback.
                golden=SOURCE/f'extension40/media/step_035000/raw{raw:03d}.png'
                with Image.open(golden) as im: golden_front=np.asarray(im.convert('RGB'))[:,480:960]
                error=int(abs(disp(rgb(data['joint_rgb'])).astype('i2')-golden_front.astype('i2')).max());assert error==0,(raw,error)
                row=dict(raw=raw,camera='CAM_FRONT',checkpoint_sha256=EXPECTED,selected_sha256=sha(selected),size=[480,320],model_static_size=[1536,1024],model_static_resampling='Pillow.LANCZOS',owners=tags,scale=float(bundle.scale),timestamp=float(cam.timestamp),K=[[cam.fx,0,cam.cx],[0,cam.fy,cam.cy],[0,0,1]],c2w=arr(cam.c2w).tolist(),w2c=arr(cam.world_view_transform).T.tolist(),physical_camera_errors=errors,selected_playback_front_max_pixel_error=error,golden_sha256=sha(golden),checks=checks,A20_float_nonzero=int(np.count_nonzero(alpha)),A20_float_max=float(alpha.max()),A20_quantized_nonzero=int(np.count_nonzero(rgba[:,:,3])),raw119_old_anchor_bypass=False,contains_observed_rgb=False,updates=0,release_semantics='A20 geometry only removed; native parent lighting/caster retained',files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='receipt.json'})
                write(mark,row);rows.append(row)
                print('LAYER_COMPLETE',raw,archive.stat().st_size,'bytes',flush=True)
    receipt=dict(status='complete',checkpoint_sha256=EXPECTED,frames=frames,rows=rows,seconds=time.monotonic()-begun,training_updates=0,power_actions=0,raw_uncompressed_estimate_bytes=199*(4*(3+1+1+len(rows[0]['owners']))+5*len(rows[0]['owners'])+3)*320*480*4)
    write(HERE/('layers_replay_complete.json' if a.replay else 'layers_full_complete.json' if a.full else 'layers_complete.json'),receipt)

if __name__=='__main__': main()
