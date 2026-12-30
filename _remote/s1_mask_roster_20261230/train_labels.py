"""Read-only scene 065 supervision audit. Run with hyporender-cpu -IB train_labels.py [--write].
No model loads. Camera tracks are independent from the projected-mask generator.
"""
import os, sys, io, json, pickletools, zipfile, re, hashlib, math, shutil
from pathlib import Path
from collections import Counter, defaultdict
os.environ["CUDA_VISIBLE_DEVICES"]=""
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"s1_unified_20261223"))
import clock_check as clock
import numpy as np
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
if not __debug__:raise ValueError("assertions required")
W=Path("/root/autodl-tmp/_wsjob")
F=W/"s1_vehicle_full_20261230"
U=W/"s1_vehicle_b6_20261229"
OLD=W/"s1_h35_20261227/coord/D/runtime"
FULL=F/"runtime"
MV=W/"s1_multiview_a9_20261204"
CAM=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
def read(p):return json.loads(Path(p).read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def alias(a):return f"a{a-1}"
def count(m):return int(np.count_nonzero(m))
def old(i):return i%5!=4
cfg=read(FULL/"config_C.json")
ACT=cfg["dynamic_actor_ids"]
MAP={v:int(k) for k,v in read(FULL/"evidence/actor_roster.json").items()}
assert len(ACT)==16 and ACT==read(OLD/"config_C.json")["dynamic_actor_ids"]
assert MAP=={v:int(k) for k,v in read(OLD/"evidence/actor_roster.json").items()}
coverage=np.zeros(256,bool);coverage[ACT]=True
K5=np.ones((5,5),np.uint8)
K3=np.ones((3,3),np.uint8)


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def iou(a,b):
    box=(max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]))
    x=area(box)
    return x/max(1e-9,area(a)+area(b)-x)


def rect(b):
    return (b.center_x/4-b.length/8,b.center_y/4-b.width/8,
            b.center_x/4+b.length/8,b.center_y/4+b.width/8)


def tracks():
    """Match persistent camera IDs to laser object IDs without reading model labels."""
    boxes={}
    camera_counts=Counter()
    votes=defaultdict(Counter)
    strength=defaultdict(list)
    associations=0
    image_counts=Counter()
    for i,f in clock.records(*clock.SOURCES["065"]):
        for im in f.images:
            if im.name>3:continue
            image_counts["images"]+=1
            s=im.camera_segmentation_label
            image_counts["segmentation_message"]+=int(im.HasField("camera_segmentation_label"))
            image_counts["panoptic_payloads"]+=int(bool(s.panoptic_label))
        projected={r.name:r.labels for r in f.projected_lidar_labels}
        for c in f.camera_labels:
            if c.name>3:continue
            k=c.name-1
            lens=[(x.id,rect(x.box)) for x in c.labels if x.type==1]
            associations+=sum(bool(x.association.laser_object_id) for x in c.labels if x.type==1)
            boxes[i,k]=lens
            projected_ids=[(x.id.split("_FRONT")[0],rect(x.box)) for x in projected.get(c.name,[]) if x.type==1]
            for tid,b in lens:
                camera_counts[k,tid]+=1
                rank=sorted(((iou(b,r),lid,r) for lid,r in projected_ids),reverse=True)
                if not rank:continue
                score,lid,r=rank[0]
                second=rank[1][0] if len(rank)>1 else 0
                if score<.25 or score-second<.08:continue
                if max((iou(r,other) for name,other in lens if name!=tid),default=0)>score-.08:continue
                votes[k,tid][lid]+=1
                strength[k,tid,lid].append(score)
    assert len(boxes)==597 and image_counts["images"]==597
    matched={}
    details={}
    for key,n in sorted(camera_counts.items()):
        k,tid=key
        rank=votes[key].most_common()
        if not rank:continue
        lid,hits=rank[0]
        purity=hits/sum(votes[key].values())
        if hits<3 or hits/n<.20 or purity<.8:continue
        a=MAP.get(lid,254)
        matched[key]=a
        details[tid]=dict(camera=CAM[k],frames=n,hits=hits,vote_fraction=round(purity,4),
             median_iou=round(float(np.median(strength[k,tid,lid])),4),track=lid,
             actor=alias(a) if a in ACT else None)
    return boxes,matched,dict(source_sha256=clock.SOURCES['065'][-1],counts=len(camera_counts),
          camera_segmentation=dict(image_counts),vehicle_boxes=sum(camera_counts.values()),native_cross_ids=associations,matched=details)


def confidence(folder,keys):
    info=read(folder/"confidence_receipt.json")
    assert info["observations"]==len(keys) and not info["heldout_frames_used"]
    # Only inspect the literal dictionary keys of the ZIP metadata, not tensor payloads.
    with zipfile.ZipFile(folder/"training_confidence.pt") as z:
        names=[v for op,v,_ in pickletools.genops(z.read("training_confidence/data.pkl"))
               if op.name=="BINUNICODE" and re.fullmatch(r"\d{3}/CAM_FRONT(_LEFT|_RIGHT)?",v)]
    assert sorted(names)==sorted(f"{i:03}/{c}" for i,c in keys)
    return len(names)


def runs(legacy):
    folders=([U/"U05/job/formal_R",U/"U05/job/formal_SH",U/"scale_z/10000/run"] if legacy else
             [F/"fit1"/name for name in ("R","5000","10000","15000","20000","25000")])
    keys={(i,c) for i in range(199) if old(i) or not legacy for c in CAM}
    cnt,first10=Counter(),Counter()
    steps=0;cuts=[]
    for folder in folders:
        if not (folder/"finished.json").is_file():break
        end=read(folder/"finished.json")
        assert not end["counters"]["smoke"]
        h=hashlib.sha256()
        with (folder/"steps.jsonl").open("rb") as stream:
            for line in stream:
                h.update(line)
                r=json.loads(line)
                steps+=1
                k=r["raw"],r["camera_name"]
                assert r["step"]==steps and k in keys and r["stats"]["rgb_width"]==(480 if steps<500 else 960)
                assert r["stats"]["rgb_target"]==("legacy_front" if k[1]==CAM[0] else "rectified_side")
                cnt[k]+=1
                if steps<=10000:first10[k]+=1
        assert steps==end["step"]
        cuts.append([steps,h.hexdigest()])
    assert steps>=10000 and set(cnt)==set(first10)==keys
    return cnt,first10,dict(steps=steps,views=len(cnt),confidence_keys=confidence(folders[0],keys),
        log_sha256=cuts,new_draws=sum(n for (i,_),n in cnt.items() if not old(i)))


def calibration():
    result={}
    for k,(name,c) in enumerate((n,read(MV/"data/calibration.json")[n]) for n in CAM):
        K=np.array(c["K"])
        x,y=cv2.initUndistortRectifyMap(K,np.array(c["source_distortion"]),None,K,(480,320),cv2.CV_32FC1)
        result[k]=(x,y)
    return result


def independent(boxes,k,sem,valid,xy):
    # Exclusive inner support of camera-image annotation tracks. Demand vehicle semantics.
    cover=np.zeros((320,480),np.int16)
    inner=np.zeros_like(cover)
    def region(b,frac):
        x,y,u,v=b
        dx=max(1.,frac*(u-x)) if frac>0 else -1.
        dy=max(1.,frac*(v-y)) if frac>0 else -1.
        return (slice(max(0,math.ceil(y+dy)),max(0,math.floor(v-dy)+1)),
                slice(max(0,math.ceil(x+dx)),max(0,math.floor(u-dx)+1)))
    for j,(tid,b) in enumerate(boxes,1):
        cover[region(b,0)]+=1
        inner[region(b,.12)]=j
    inner[cover!=1]=0
    rectified=cv2.remap(inner,*xy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    rectified[cv2.erode((valid&(sem>=13)&(sem<=18)).astype('B'),K3,borderValue=0)==0]=0
    return rectified


def front(i,base,hashes):
    a=f"0065{i:03}.png"
    folder=base/"inputs"
    p=folder/"mask/mask_0/Annotations"/a
    q=folder/"dynamic_masks/dynamic_mask_0"/a
    labels,md=p.read_bytes(),q.read_bytes()
    hashes.update(hashlib.sha256(labels).digest()+hashlib.sha256(md).digest())
    x=cv2.imdecode(np.frombuffer(labels,dtype='B'),-1)
    y=cv2.imdecode(np.frombuffer(md,dtype='B'),0)
    assert x.shape==(1280,1920) and y.shape==(320,480)
    assert not (folder/"dynamic_masks/shadow_mask_0"/a).exists()
    return x[::4,::4].copy(),y>0


def positive_core(im):
    # Same as 1 - max_pool2d(1-mask,5,1,2) per actor, with a minimum of eight.
    lo=cv2.erode(im,K5,borderType=cv2.BORDER_CONSTANT,borderValue=255)
    hi=cv2.dilate(im,K5,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    core=np.where((lo==hi)&coverage[im],im,0).astype('B')
    sizes=np.bincount(core.ravel(),minlength=256)
    core[sizes[core]<8]=0
    return core

def verified_inputs():
    views={}
    for base in (OLD,FULL):
        c=read(base/"config_C.json")
        path=Path(c["front3_views"])
        assert digest(path)==c["front3_views_sha256"]
        v={(r["raw"],r["camera"]):r for r in read(path)}
        assert len(v)==597
        if base==FULL:assert all(r['train'] for r in v.values())
        else:
            # Old training followed raw split in the actual loader, not these manifest flags.
            flags=sorted({i for (i,_),v0 in v.items() if v0['train']!=old(i)})
            print("old manifest flag mismatches",flags,flush=True)
        views[base]=v
    for key,v in views[FULL].items():
        u=views[OLD][key]
        assert v["input_sha256"]==u["input_sha256"]
        assert all(v[f]==u[f] for f in ("instance","semantic","valid","image"))
    assert Path(read(OLD/"config_C.json")["front3_views"])==W/"s1_h35_20261227/coord/scene/views.json"
    for src in ("base_code/pair_losses.py","engine/utils/paper_masks.py","code/compact_io.py"):
        assert digest(OLD/src)==digest(FULL/src)
    def branch(root):
        return (root/"base_code/front3_data.py").read_text().split("class PhysicalViews:")[1].split("def add_side_cameras")[0]
    assert branch(OLD)==branch(FULL)
    return views[FULL], flags


def read_masks(v):
    cache={}
    for k in ('instance','semantic','valid'):
        blob=Path(v[k]).read_bytes()
        assert sha(blob)==v["input_sha256"][k]
        cache[k]=(np.load(io.BytesIO(blob),allow_pickle=False) if k=="semantic" else
                  cv2.imdecode(np.frombuffer(blob,dtype="B"),-1))
    ids,sem,valid=cache["instance"],cache["semantic"],cache["valid"]>0
    assert ids.shape==sem.shape==valid.shape==(320,480)
    known=coverage[ids]&(sem>=13)&(sem<=18)
    ev=np.where(valid&known,ids,0).astype('B')
    side=np.where(valid&(known|((ids==0)&(sem<=10))),ids,255).astype('B')
    assert np.array_equal(np.where(coverage[side],side,0),ev)
    return ids,sem,valid,ev,side


def histogram(a):
    return np.bincount(a.ravel(),minlength=256)


def tally(out,actor,counts):
    if actor in ACT:out[alias(actor)].update(counts)


def audits():
    for p in (W,HERE):assert shutil.disk_usage(p).free>10**10
    views,flags=verified_inputs()
    u,u10,prior=runs(True)
    f,f10,current=runs(False)
    prior["metadata_flag_mismatch_raws"]=flags
    prior["actual_split_source"]="optimizer logs and confidence metadata"
    print('checked logs',prior['views'],current['views'],current['steps'],flush=True)
    boxes,matched,binding=tracks()
    print('matched camera tracks',len(matched),flush=True)
    calibration_maps=calibration()
    hashes=[hashlib.sha256(),hashlib.sha256()]
    patches=[]
    rows=[]
    splits={name:{alias(a):Counter() for a in ACT} for name in ("shared","added")}
    mix=defaultdict(Counter)
    obs=defaultdict(Counter)
    incidents=defaultdict(list)
    cameras=defaultdict(Counter)
    total=Counter()
    for (i,c),v in sorted(views.items()):
        k=CAM.index(c)
        part="shared" if old(i) else "added"
        de=splits[part]
        counts=cameras[c]
        inst,sem,valid,ev,side=read_masks(v)
        xy=calibration_maps[k]
        assert np.array_equal(valid,(xy[0]>=0)&(xy[0]<1919/4)&(xy[1]>=0)&(xy[1]<1279/4))
        assert i in range(199) and u10[i,c]>=int(old(i)) and f10[i,c]>=1
        lens=boxes[i,k]
        anchor=independent(lens,k,sem,valid,xy)
        if not k:
            a0,d0=front(i,OLD,hashes[0])
            a1,d1=front(i,FULL,hashes[1])
            diff=a0!=a1
            assert np.array_equal(diff,d0!=d1)
            if diff.any():
                assert np.all(a0[diff]==0) and np.all(a1[diff]==4) and np.all(d1[diff])
                patches.append(dict(raw=i,changed=count(diff),shared=old(i)))
            def rectify(a):
                return cv2.remap(a,*xy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            common=valid&(rectify(np.zeros_like(a1))==0)
        else:
            a0=a1=side
            d0=d1=coverage[side]
            def rectify(a):return a
            common=valid
        core0=positive_core(a0)
        core=positive_core(a1)
        t=rectify(a1)
        tc=rectify(core)
        initial=rectify(a0)
        tc0=rectify(core0)
        pd=coverage[t]
        carry=coverage[ev]
        inter=common&pd&carry&(t==ev)
        sel=common&pd
        other=common&carry
        veh=(sem>=13)&(sem<=18)
        n0,n1,ic0,ic=map(histogram,(a0,a1,core0,core))
        ep,pa,pb,same,wrong,none,wrongcore=map(histogram,
            (ev,t[sel],ev[other],t[inter],t[sel&carry&(ev!=t)],t[sel&~veh],
             tc[common&coverage[tc]&carry&(ev!=tc)]))
        counts.update(views=1,train=int(pa[ACT].sum()),eval=int(pb[ACT].sum()),
            same=int(same[ACT].sum()),different_id=int(wrong[ACT].sum()),non_vehicle_sem=int(none[ACT].sum()))
        if k:assert np.array_equal(t[sel],ev[other]) and not wrong[ACT].sum()
        cards=[]
        for a in ACT:
            if not (n0[a] or n1[a] or ep[a]):continue
            nn,pp,cc,qq=int(n1[a]),int(ep[a]),int(ic[a]),int(ic0[a])
            valid_id=int(cc>=8)
            tally(de,a,dict(train_px=nn,train_views=int(nn>0),legacy_px=int(n0[a]),
                usable_core_px=cc,legacy_core_px=qq,identity_views=valid_id,
                legacy_identity_views=int(qq>=8),u10_identity_draws=u10[i,c]*int(qq>=8),
                f10_identity_draws=f10[i,c]*valid_id,full_identity_draws=f[i,c]*valid_id,
                eval_px=pp,eval_views=int(pp>0),eval_main_views=int(pp>=128),
                common_train=int(pa[a]),common_eval=int(pb[a]),common_same=int(same[a]),
                different_id=int(wrong[a]),core_different_id=int(wrongcore[a]),nonvehicle_sem=int(none[a])))
            cards.append([a,int(n0[a]),nn,qq,cc,pp,int(same[a]),int(wrong[a])])
        rows.append([i,k,u10[i,c],f10[i,c],f[i,c],cards])
        # For each physically isolated camera annotation, count model identities.
        # Include camera tracks with no reliable 3D match in the mixing audit.
        y,x=np.nonzero((anchor>0)&common)
        labels=anchor[y,x]
        seen=defaultdict(list)
        for j in np.unique(labels):
            tid,b=lens[j-1]
            target=matched.get((k,tid))
            tag=tid
            field=labels==j
            if count(field)<8:continue
            yy,xx=y[field],x[field]
            target_hist=histogram(t[yy,xx])
            base_hist=histogram(initial[yy,xx])
            eval_hist=histogram(ev[yy,xx])
            core_hist=histogram(tc[yy,xx])
            old_core_hist=histogram(tc0[yy,xx])
            area=len(yy)
            if target in ACT:
                g=target
                total['matched_anchor_pixels']+=area
                def mismatches(h):return int(h[ACT].sum()-h[g])
                tally(de,g,dict(anchor_views=1,anchor_px=area,anchor_hit=int(target_hist[g]),
                     anchor_static=int(target_hist[0]),anchor_other=mismatches(target_hist),
                     anchor_invalid=area-int(target_hist[0])-int(target_hist[ACT].sum()),
                     anchor_eval_hit=int(eval_hist[g]),anchor_eval_other=mismatches(eval_hist),
                     anchor_legacy_hit=int(base_hist[g]),anchor_old_other=mismatches(base_hist),
                     anchor_old_other_core=mismatches(old_core_hist),anchor_other_core=mismatches(core_hist)))
                if area-int(target_hist[g])>=8:
                    incidents[alias(g)+'_missing'].append([area-int(target_hist[g]),i,k,area,
                           int(target_hist[0]),mismatches(target_hist),int(eval_hist[g])])
            for a in ACT:
                m0,m1,mm,cn,co=[int(h[a]) for h in (base_hist,target_hist,eval_hist,core_hist,old_core_hist)]
                if not (m0 or m1 or mm):continue
                typ=('same' if target==a else 'other' if target in ACT else 'unresolved')
                mix[a,k,tag,typ,part].update(train=m1,eval=mm,core=cn,legacy=m0,legacy_core=co,
                   train_views=int(m1>=8),eval_views=int(mm>=8),core_views=int(cn>=8))
                if typ=='other':
                    tally(de,a,dict(intrusion=m1,intrusion_core=cn,legacy_intrusion=m0,legacy_intrusion_core=co,
                     eval_intrusion=mm,other_u10_exposures=co*u10[i,c],other_f10_exposures=cn*f10[i,c],
                     other_full_exposures=cn*f[i,c]))
                    if max(m1,mm)>=8:
                        incidents[alias(a)+'_intrusion'].append([max(m1,mm),i,k,alias(target),m1,cn,mm,area])
                if max(m1,mm)>=8:
                    seen[a].append((tid,target,m1,cn,mm))
                obs[a,k,tag].update(train=m1,eval=mm,core=cn)
        for a,col in seen.items():
            for field,name in ((2,'train'),(3,'core'),(4,'eval')):
                hits=[(v[field],v[0],alias(v[1]) if v[1] in ACT else None) for v in col if v[field]>=8]
                if len(hits)<2:continue
                hits.sort(reverse=True)
                tally(de,a,{'mixed_'+name+'_views':1})
                incidents[alias(a)+'_mixed_'+name].append([hits[1][0],i,k,hits])
        if not k:
            total.update(front_dynamic_diff=count(d0!=d1),full_dyn_without_known=count(d1&~coverage[a1]),
                         known_without_dyn=count(~d1&coverage[a1]))
    assert len(rows)==597 and sum(p['changed'] for p in patches)==read(F/"data_verified.json")["added"]
    for de in splits.values():
        for cell in de.values():
            n=cell["common_train"]+cell["common_eval"]-cell["common_same"]
            if n:cell["aligned_iou"]=round(cell["common_same"]/n,5)
    summary={}
    for a in ACT:
        summary[alias(a)]=[
            dict(camera=k,track=tag,mapped=(alias(matched[k,tag]) if matched.get((k,tag)) in ACT else None),
                 totals=dict(val),shared=dict(mix[a,k,tag,typ,"shared"]),added=dict(mix[a,k,tag,typ,"added"]))
            for (aa,k,tag),val in sorted(obs.items(),key=lambda r:-max(r[1]["train"],r[1]["eval"]))
            if aa==a and max(val["train"],val["eval"])>=8
            for typ in [('same' if matched.get((k,tag))==a else 'other' if matched.get((k,tag)) in ACT else 'unresolved')]]
    evidence=[OLD/"base_code/front3_data.py",FULL/"base_code/front3_data.py",FULL/"base_code/pair_losses.py",
            FULL/"base_code/ablation_models.py",FULL/"engine/utils/hybrid30k_losses.py",
            FULL/"code/train.py",FULL/"engine/utils/paper_masks.py",FULL/"code/compact_io.py",
            MV/"code/prepare_views.py",MV/"code/prepare_masks.py",MV/"data/calibration.json",
            HERE.parent/"s1_vehicle_full_20261230/full_eval.py",HERE.parent/"s1_d_hires_20261227/dual.py"]
    keys=["lambda_identity","editable_identity_ramp_end","ablation_projection_interval",
          "ablation_projection_weight","hybrid_lambda_dynamic_opacity","hybrid_lambda_dynamic_rgb",
          "hybrid_lambda_static_rgb","hybrid_lambda_sky_rgb"]
    assert all(cfg[k]==read(OLD/"config_C.json")[k] for k in keys)
    spec=dict(version=1,script=digest(__file__),loss_weights={k:cfg[k] for k in keys},
        evidence={str(p):digest(p) for p in evidence},source=dict(legacy=str(OLD),full=str(FULL),
            eval=str(HERE.parent/'s1_vehicle_full_20261230/full_eval.py'),
            front_sha256=[h.hexdigest() for h in hashes],views_sha256=[digest(Path(read(r/'config_C.json')['front3_views'])) for r in (OLD,FULL)]),
        actors={alias(a):a for a in ACT},cameras=CAM,old=prior,full=current,
        camera_tracks=binding,summary=total,by_camera=cameras,parts=splits,patches=patches,
        track_evidence=summary,examples={key:sorted(vals,reverse=True)[:6] for key,vals in sorted(incidents.items())},
        method=[
          "All counts on 480x320. Identity is a 5x5 erosion, min eight pixels, computed on the training grid before any warp. Camera loss exposures multiply projected core counts by actual optimizer draws and are not gradient magnitudes.",
          "Compare only on common calibrated support. FRONT labels are nearest sampled from native legacy PNG and then Brown-rectified for comparison. Sides use exactly the evaluation proxy identities. Evaluation expands into a 960 chart with high-res validity separately.",
          "Camera evidence uses original Waymo 2D image tracks, not training masks. Trim 12 percent per edge with a one pixel minimum, veto one-pixel-expanded overlaps with other vehicle boxes and require 3x3 vehicle semantic support. At least eight surviving points per frame. No LiDAR points used.",
          "Cross-ID is inferred using reciprocal best camera vs dataset-projected box IoU >=0.25 and both gaps >=0.08. Require >=3 votes, votes in >=20 percent of camera track frames and >=80 percent purity. This gives trajectory associations, not per-pixel truth.",
          "Cases sharing distinct same-camera tracks do not require a 3D cross-ID. Semantics are shared with side and evaluation masks. Unresolved identities are omitted from intrusion totals. Excluded boundary pixels and occlusion cannot establish absence or total recall.",
          "a19 and a23 follow a shared camera track and may denote separate components of one vehicle. Cross-label counts include this pair. Do not interpret that pair as two independent road vehicles.",
          "A wrong positive identity core rewards the assigned visible Gaussian owner. Identity-only swaps keep the dynamic union. False static labels penalize visible dynamic opacity and can route RGB to static. Side invalid labels 255 are not static negatives.",
          "shared = 480 originally trained views. added = 117 originally held out views. Legacy labels on added rows are counterfactual; their old optimizer draw counts are zero."],
        layout=dict(rows="raw,camera_idx,U10 draws,F10 draws,F last draws,nonempty actors",
                    actors="owner,legacy px,full px,legacy usable core,full usable core,eval px,aligned same,aligned different ID",
                    missing="nonmatching anchor px,raw,camera_idx,anchor px,static px,other active ID px,eval same px",
                    intrusion="max(train,eval),raw,camera_idx,other actor,train,train core,eval,anchor pixels",
                    mixed="second track pixels,raw,camera_idx,[(pixels,camera_track,matched_actor)]"),
        rows=rows)
    return spec



def _camera_boxes():
    """Only parse the annotated 2D camera boxes. Do not project 3D labels or read returns."""
    out={}
    for i,frame in clock.records(*clock.SOURCES["065"]):
        for row in frame.camera_labels:
            if row.name<=3:
                out[i,row.name-1]=[(x.id,rect(x.box)) for x in row.labels if x.type==1]
    assert len(out)==597
    return out


def _score(matrix,groups):
    result={}
    pairs={}
    for name,ids in groups.items():
        m=matrix[ids,:].sum(axis=0)
        pos=int(m[ids].sum())
        other=int(m[ACT].sum())-pos
        intrusion=int(matrix[:,ids].sum())-pos
        n=int(m.sum())
        assert n==pos+other+int(m[0])+int(m[255])
        result[name]=dict(support=n,correct=pos,wrong=other,background=int(m[0]),ignored=int(m[255]),
                          intrusion=intrusion,correct_fraction=round(pos/n,6) if n else None)
        for name2,ids2 in groups.items():
            x=int(m[ids2].sum())
            if name!=name2 and x:
                pairs[name+"->"+name2]=x
    total={k:sum(d[k] for d in result.values()) for k in ("support","correct","wrong","background","ignored","intrusion")}
    assert total["wrong"]==total["intrusion"]==sum(pairs.values())
    return dict(total=total,by_actor=result,pairs=pairs)


def check_candidate(folder=None, *, key="fusion", id_map=None):
    """Check 597 physical labels. None uses the original evaluation proxy.

    folder / '{raw:03}_{camera}.npz', key is uint8 [320,480], raw owner
    1-based IDs, 0 background and 255 abstention. id_map replaces the
    frozen cross-ID relation with {Waymo camera UUID: owner ID}.
    'wrong' counts another active identity assigned within this reference actor.
    'intrusion' counts this predicted ID assigned to other reference actors.
    """
    if folder is not None:folder=Path(folder)
    if id_map is None:
        details=read(HERE/"train_labels.json")["camera_tracks"]["matched"]
        id_map={tid:int(v["actor"][1:])+1 for tid,v in details.items() if v["actor"] is not None}
        origin="frozen camera-ID association, no depth or laser points in pixels"
    else:
        id_map=dict(id_map)
        origin="caller-provided camera UUID to owner ID"
    if not id_map or any(type(i)!=int or i not in ACT for i in id_map.values()):
        raise ValueError("expected camera UUIDs mapped to 1-based active owners")
    calibration_maps=calibration()
    boxes=_camera_boxes()
    if not set(id_map)<={tid for group in boxes.values() for tid,b in group}:
        raise ValueError("unknown camera track ID")
    matrix=np.zeros((256,256),np.int64)
    part={k:np.zeros_like(matrix) for k in ("shared","added",*CAM)}
    digestor=hashlib.sha256()
    views=read(cfg["front3_views"])
    assert len(views)==597 and len({(v["raw"],v["camera"]) for v in views})==597
    mapped_views=0
    for v in sorted(views,key=lambda v:(v['raw'],v['camera'])):
        raw,c=v["raw"],v["camera"]
        k=CAM.index(c)
        semantic=Path(v["semantic"]).read_bytes()
        valid=Path(v["valid"]).read_bytes()
        assert sha(semantic)==v["input_sha256"]["semantic"] and sha(valid)==v["input_sha256"]["valid"]
        sem=np.load(io.BytesIO(semantic),allow_pickle=False)
        valid=cv2.imdecode(np.frombuffer(valid,dtype="B"),0)>0
        lens=boxes[raw,k]
        anchor=independent(lens,k,sem,valid,calibration_maps[k])
        xy=calibration_maps[k]
        if k==0:
            # Keep exactly the common footprint used by the three-way training comparison.
            ok=cv2.remap(np.zeros_like(valid,dtype="B"),*xy,cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT,borderValue=255)==0
            anchor[~ok]=0
        sizes=np.bincount(anchor.ravel(),minlength=len(lens)+1)
        ids=np.array([0]+[id_map.get(tid,0) for tid,b in lens],dtype="B")
        ids[sizes<8]=0
        expected=ids[anchor]
        if folder is None:
            _,_,_,prediction,_=read_masks(v)
        else:
            path=folder/f"{raw:03}_{c}.npz"
            with np.load(path,allow_pickle=False) as z:
                prediction=z[key]
            if prediction.dtype!=np.uint8 or prediction.shape!=(320,480) or not np.all(
                    coverage[prediction]|(prediction==0)|(prediction==255)):
                raise ValueError(f"invalid owner IDs or dimensions {path}")
        digestor.update(hashlib.sha256(prediction.tobytes()).digest())
        mask=expected>0
        if not mask.any():continue
        mapped_views+=1
        selected=(expected[mask],prediction[mask])
        np.add.at(matrix,selected,1)
        np.add.at(part[c],selected,1)
        np.add.at(part["shared" if old(raw) else "added"],selected,1)
    strict={alias(a):[a] for a in ACT}
    groups={alias(a):[a] for a in ACT if a not in (20,24)}
    groups['a19+a23']=[20,24]
    assert np.array_equal(part["shared"]+part["added"],matrix)
    result=dict(views=len(views),reference_views=mapped_views,candidate=str(folder) if folder else "legacy_eval_proxy",
                key=key if folder else None,raster_digest=digestor.hexdigest(),source=origin,
                id_map_sha256=sha(json.dumps(id_map,sort_keys=True).encode()),
                strict=_score(matrix,strict),grouped=_score(matrix,groups),
                parts={k:_score(v,strict)["total"] for k,v in part.items()})
    if folder is None and origin.startswith("frozen"):
        report=read(HERE/"train_labels.json")
        assert result["strict"]["total"]["support"]==report["summary"]["matched_anchor_pixels"]
        for a,score in result["strict"]["by_actor"].items():
            for dest,src in (("support","anchor_px"),("correct","anchor_eval_hit"),
                             ("wrong","anchor_eval_other"),("intrusion","eval_intrusion")):
                assert score[dest]==sum(v[a].get(src,0) for v in report["parts"].values()),(a,dest)
    return result


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--write"])
    result=audits()
    payload=json.dumps(result,allow_nan=False,separators=(",",":")).encode()+b"\n"
    if "--write" in sys.argv:
        path=HERE/"train_labels.json"
        if path.is_file():assert path.read_bytes()==payload
        else:
            with path.open("xb") as f:f.write(payload)
        assert digest(path)==sha(payload)
    print("PASS",len(payload),sha(payload),result['summary'],result['by_camera'])
    for a in ("a20","a23","a25","a3"):
        print(a,[(t["camera"],t["track"][:6],t["mapped"],t["totals"]) for t in result['track_evidence'][a][:6]])
