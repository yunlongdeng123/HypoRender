"""因果历史只构造当前几何下的局部输入先验；不混合最终输出。"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from .local_edit import correspondence, sample
from .reference_probe import _frame, call_seed, conditions as original_conditions, read, prediction, history_geometry, select_history


def image_array(path, mode="RGB", size=None):
    with Image.open(path) as image:
        image = image.convert(mode)
        if size and image.size != size:
            image = image.resize(size, Image.Resampling.BOX)
        return np.asarray(image).copy()


def mix_rgba(current, donor, weight):
    """预乘空间混合；零权重处连隐藏RGB一起逐字节保留。"""
    a, b = current.astype("f4") / 255, donor.astype("f4") / 255
    w = weight[..., None]
    alpha = (1-w)*a[..., 3:] + w*b[..., 3:]
    premul = (1-w)*a[..., :3]*a[..., 3:] + w*b[..., :3]*b[..., 3:]
    rgb = np.divide(premul, alpha, out=np.zeros_like(premul), where=alpha > 1e-6)
    result = np.rint(np.concatenate([rgb, alpha], -1)*255).clip(0,255).astype("u1")
    result[weight == 0] = current[weight == 0]
    return result


def _static(root, job, donor, settings):
    raw, past = job["raw"], donor["raw"]
    current, previous = _frame(root, raw), _frame(root, past)
    with np.load(root / "assets/poses.npz", allow_pickle=False) as z:
        poses = {k:z[k] for k in z.files}
    xy, valid = correspondence(current, previous, poses)
    with np.load(root / "assets/vehicle_regions.npz", allow_pickle=False) as z:
        targets = np.unpackbits(z["targets_packed"], axis=-1)[..., :480].astype(bool)
    native = current["native"].astype("f4")
    # 固定的来源先验：原目标车辆支撑，以及原生道路中偏紫的长残影。
    # 不读取旧修复RGB、实拍RGB或实拍评分掩码。
    magenta = .5*(native[...,0]+native[...,2])-native[...,1]
    yy, xx = np.indices((320,480))
    repair = binary_dilation(targets[raw] | ((yy >= 176) & (magenta >= 3)), iterations=8)
    plane = np.asarray(read(root/"assets/ground.json")["ground_proxy"]["plane_world"])
    rays = np.stack([xx,yy,np.ones_like(xx)],-1) @ np.linalg.inv(poses["K_raster"][raw]).T
    camera = rays*current["geometry"]["static_depth_m"][...,None]
    inv = np.linalg.inv(poses["T_camera_from_world"][raw])
    world = camera @ inv[:3,:3].T + inv[:3,3]
    valid &= ((yy >= 176) & repair & (np.abs(world@plane[:3]+plane[3]) <= .3) &
              (current["geometry"]["static_alpha"] > .8) &
              (sample(previous["geometry"]["static_alpha"],xy) > .8))
    if not valid.any():
        return None, {"reason":"no_valid_local_road_correspondence","pixels":0}
    # 原生480网格承担几何与可见性；高分辨率条件只接受这些位置的先验。
    past_rgb = image_array(root/donor["path"],size=(480,320)).astype("f4")
    warped = sample(past_rgb,xy)
    low_weight = settings["strength"]*np.minimum(distance_transform_edt(valid)/2,1)
    with Image.open(root/job["primary"]) as im:
        original_mode = im.mode
        original_alpha = im.getchannel("A").copy() if im.mode == "RGBA" else None
        original = np.asarray(im.convert("RGB")).copy()
        size = im.size
    high_weight = np.asarray(Image.fromarray(low_weight.astype("f4")).resize(size,Image.Resampling.BILINEAR))
    support = np.asarray(Image.fromarray(valid.astype("f4")).resize(size,Image.Resampling.BILINEAR))
    high_rgb = np.stack([np.asarray(Image.fromarray((warped[...,c]*valid).astype('f4')).resize(size,Image.Resampling.BILINEAR)) for c in range(3)],-1)
    high_rgb = np.divide(high_rgb,support[...,None],out=np.zeros_like(high_rgb),where=support[...,None]>0)
    result = np.rint(original*(1-high_weight[...,None])+high_rgb*high_weight[...,None]).clip(0,255).astype("u1")
    result[high_weight == 0] = original[high_weight == 0]
    out = Image.fromarray(result).convert(original_mode)
    if original_alpha is not None:out.putalpha(original_alpha)
    return out, {"pixels":int(valid.sum()),"repair_pixels":int(repair.sum()),
                 "changed_pixels":int(np.any(result!=original,axis=-1).sum()),
                 "outside_weight_max_error":int(np.abs(result.astype(int)-original)[high_weight==0].max(initial=0)),
                 "scope":"native depth correspondence and ground-plane support; RGB input prior only"}


def _bbox(alpha):
    y,x=np.where(alpha >= 8)
    if not len(x):raise ValueError("native actor support empty")
    return np.array([x.min(),y.min(),x.max()+1,y.max()+1],dtype=float)


def _actor(root,manifest,job,donor,settings):
    from .native_reference_composition import register_actor
    donor_root=Path(donor.get("run_root",root))
    actor,audit=register_actor(donor_root,Path(manifest["native_source"]),donor.get("group","D"),donor["raw"])
    current_native=image_array(root/f"assets/{job['raw']:03d}/native_a20_rgba.png","RGBA")
    donor_native=image_array(root/f"assets/{donor['raw']:03d}/native_a20_rgba.png","RGBA")
    a,b=_bbox(current_native[...,3]),_bbox(donor_native[...,3])
    primary=image_array(root/job["primary"],"RGBA")
    yy,xx=np.indices(primary.shape[:2]);x=xx.astype(float);y=yy.astype(float)
    if job["source_layer"]=="roi":
        mapping=read(root/"assets/roi_manifest.json")[f"raw{job['raw']:03d}"]
        x=(x+.5)/mapping["scale"]+mapping["crop_xywh"][0]-.5
        y=(y+.5)/mapping["scale"]+mapping["crop_xywh"][1]-.5
    donor_x=(x+.5-a[0])/(a[2]-a[0])*(b[2]-b[0])+b[0]-.5
    donor_y=(y+.5-a[1])/(a[3]-a[1])*(b[3]-b[1])+b[1]-.5
    xy=np.stack([donor_x,donor_y],-1)
    value=actor.astype("f4")/255
    alpha=sample(value[...,3],xy)
    premul=sample(value[...,:3]*value[...,3:],xy)
    rgb=np.divide(premul,alpha[...,None],out=np.zeros_like(premul),where=alpha[...,None]>1e-6)
    warped=np.rint(np.concatenate([rgb,alpha[...,None]],-1)*255).clip(0,255).astype("u1")
    lower=a[1]+settings["actor_lower_fraction"]*(a[3]-a[1])
    weight=settings["strength"]*np.clip(y-lower,0,1)
    weight*=((x>=a[0]-2)&(x<a[2]+2)&(y<a[3]+2))
    weight*=((primary[...,3]>0)|(warped[...,3]>0))
    result=mix_rgba(primary,warped,weight)
    return Image.fromarray(result), {"pixels":int((weight>0).sum()),
        "changed_pixels":int(np.any(result!=primary,axis=-1).sum()),
        "outside_weight_max_error":int(np.abs(result.astype(int)-primary)[weight==0].max(initial=0)),
        "scope":"native actor bbox-normalized lower-body input prior; no hidden 3D correspondence",
        "donor_registration":audit}


def conditions(root,manifest,job):
    root=Path(root)
    old={k:v for k,v in manifest.items() if k!="history_policy"}
    if manifest["history_policy"]=="aligned_dual_stream_v1":
        # 目标流恒定42，记忆流恒定43；记忆不读取目标流自身的历史输出。
        proxy={**job,"group":"C"}
        call=original_conditions(root,old,proxy);call['job']=job
        memory=Path(manifest['memory_root']);candidates=[]
        for raw in manifest['windows'][job['window']]:
            if not 0<job['raw']-raw<=manifest['history']['maximum_frame_gap']:continue
            p=memory/prediction('C',job['layer'],raw)
            if not p.is_file() or not p.with_suffix('.json').is_file():continue
            rec=read(p.with_suffix('.json'))
            if rec.get('status')=='prediction_complete' and rec['effective_call']['seed']!=manifest['memory_seed']:
                raise ValueError('记忆流seed与固定记忆契约不同')
            item={**rec.get('job',{}),'completed':rec.get('status')=='prediction_complete',
                  'is_prediction':rec.get('raw_prediction_before_postprocessing') is True,
                  'path':str(p),'run_root':str(memory)}
            item['geometry']=history_geometry(root,job['raw'],raw,job['layer'],manifest['history'])
            candidates.append(item)
        history=select_history(job,candidates,manifest['history']['maximum_frame_gap'],required_group='C')
        call['history_candidates']=candidates
        call['history_fallback_to_C']=history is None
    else:
        call=original_conditions(root,old,job)
        history=next((x for x in call["ordered_images"] if x["role"]=="causal_history"),None)
    if job["group"]!="D":return call
    call["ordered_images"]=call["ordered_images"][:2]
    call["history_policy"]=manifest["history_policy"]
    if history:
        donor_record=read((root/history["path"]).with_suffix(".json"))
        donor_seed=donor_record["effective_call"]["seed"]
        if donor_seed==call_seed(manifest,job) and manifest["history_policy"]!="aligned_local_fixed_seed_v1":
            raise ValueError("独立seed策略的目标与历史供体不得重用seed")
        try:
            if job["layer"]=="static":out,audit=_static(root,job,history,manifest["local_prior"])
            else:out,audit=_actor(root,manifest,job,history,manifest["local_prior"])
        except ValueError as error:
            out,audit=None,{"reason":"invalid_donor_registration","error":str(error)}
        if out is not None and audit.get("changed_pixels",0):
            path=f"conditions/D/{job['layer']}_{job['raw']:03d}_from_{history['raw']:03d}.png"
            dest=root/path;dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.tmp');out.save(temp,format='PNG');temp.replace(dest)
            call["ordered_images"][0]={"role":"current_geometry_with_local_history","path":path}
            call["local_history"]={"donor":history,"donor_seed":donor_seed,
                "same_seed_as_target":donor_seed==call_seed(manifest,job),
                "strength":manifest["local_prior"]["strength"],**audit}
            call["history_fallback_to_C"]=False
        else:
            call["history_fallback_to_C"]=True
            call["rejected_history"]={"donor":history,**audit}
    call["ordered_image_sha256"]=[hashlib.sha256((root/x["path"]).read_bytes()).hexdigest() for x in call["ordered_images"]]
    return call
