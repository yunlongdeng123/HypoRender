"""CPU-only same-frame supplements. This script never writes to observations/."""
from pathlib import Path
import sys, json, argparse
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"observations"))
import build as b
import numpy as np

SOURCE=b.HERE
PIN="fc03e4fea5a498d826cbbbab95a2d7ea2e5d54d2b7d3fe6492d1f90af28fc6e8"
STAGES={"four":[136,138,140,176],"clip":list(range(128,145)),"full":list(range(199))}
DEFS={"raw":np.int32,"local":np.float32,"rgb":np.uint8,"uv":np.float32,
      "lidar_index":np.int32,"depth":np.float32}

def read_base(manifest,split):
    path=SOURCE/(split+".npz")
    b.verified(path,manifest["packages"][split]["sha256"])
    with np.load(path,allow_pickle=False) as z:
        data=dict(z)
    b.check(data["raw"].tolist()==[i for i in range(199) if (i%5==4)==(split=="val")],"base split")
    return data

def supplement(i,frame,base,who,views,boxes,aliases):
    im=frame["views"]["front"]
    n,=np.flatnonzero(base["raw"]==i)
    a=slice(*base["offsets"][n:n+2])
    old_ids=set(base["lidar_index"][a])
    old_pixels=set(map(tuple,np.floor(base["uv"][a]+.5).astype(int)))
    b.check(len(old_ids)==len(old_pixels)==frame["seeds"],"old duplicates")
    b.check((base["camera"][a]==1).all(),"expected front support")
    row=dict(raw=i,split=frame["split"],base=len(old_ids),actor_blocked=im["blocked_by_actor"],
             extra=0,blockers={},filters={},nearest_only=True)
    # Replay only the candidate set. The published observations remain unchanged.
    _,pts,_=b.observation(i,who,views,{who:boxes[who]})
    ids=np.asarray(sorted(set(pts)-old_ids),dtype=int)
    row["pixel_candidates"]=len(ids)
    if not len(ids): return row,[]
    v=views[i,"front"]
    T=np.asarray(v["T_source_world_from_camera"])
    K=np.asarray(v["K"])
    E=np.loadtxt(b.D/f"ego_pose/{i:03d}.txt")
    scan=b.verified(b.D/f"lidar/{i:03d}.bin",frame["lidar_sha256"])
    points=np.frombuffer(scan,np.float32).reshape(-1,14)[:,3:6]
    xyz=points@E[:3,:3].T+E[:3,3]
    del scan,points
    h=(xyz-T[:3,3])@T[:3,:3]@K.T
    depth=h[:,2]
    pix=np.floor(h[:,:2]/np.maximum(h[:,2:],.1)).astype(int)
    inside=(depth>.1)&(pix>=0).all(1)&(pix<[480,320]).all(1)
    zbuf=np.full((320,480),np.inf)
    px,py=pix[inside].T
    np.minimum.at(zbuf,(py,px),depth[inside])
    t,size=boxes[who]
    actor=(xyz[ids]-t[:3,3])@t[:3,:3]
    b.check((abs(actor)<=size/2).all(),"point outside actor")
    b.check(inside[ids].all(),"projection out of bounds")
    hits={aliases[k]:b.blocked(T[:3,3],xyz[ids],{k:obj},who)
          for k,obj in boxes.items() if k!=who}
    semantic=b.evidence(v,"semantic")
    instance=b.evidence(v,"instance")
    sparse=b.evidence(v,"depth")
    colors=b.evidence(v,"image")
    valid=b.evidence(v,"valid")
    used=set()
    reject=Counter()
    blockers=Counter()
    result=[]
    row["sparse_static_depth_known"]=0
    row["ignored_instance_255"]=0
    for j,key in enumerate(ids):
        r=pts[key]
        x,y=pix[key]
        p=(x,y)
        d=depth[key]
        b.check(r["lidar_index"]==key and r["camera"]==1,"return identity")
        b.check(np.array_equal(colors[y,x],r["rgb"]) and valid[y,x]>0,"colour")
        b.check(np.max(abs(actor[j]-r["local"]))<1.e-7,"local position")
        b.check(abs(d-r["depth"])<1.e-7 and np.max(abs(h[key,:2]/d-.5-r["uv"]))<1.e-7,"projection")
        causes=[k for k,hit in hits.items() if hit[j]]
        if not causes: reject["no_box_conflict"]+=1
        elif p in old_pixels or p in used: reject["pixel_duplicate"]+=1
        elif d>zbuf[y,x]+1.e-7: reject["nearer_lidar"]+=1
        elif .2<sparse[y,x]<d: reject["nearer_static"]+=1
        elif semantic[y,x]!=11: reject["not_person_11"]+=1
        elif instance[y,x] not in (0,255): reject["vehicle_instance"]+=1
        else:
            blockers.update(causes)
            row["sparse_static_depth_known"]+=int(sparse[y,x]>.2)
            row["ignored_instance_255"]+=int(instance[y,x]==255)
            result.append(dict(raw=i,**r))
            used.add(p)
    b.check(len(used)==len(result) and not used&old_pixels,"duplicate pixel")
    row.update(filters=dict(reject),blockers=dict(blockers),extra=len(result))
    if result:
        uv=np.array([r["uv"] for r in result])
        row["uv_minmax"]=np.array([uv.min(0),uv.max(0)]).round(3).tolist()
        row["depth_minmax_m"]=np.round([min(r["depth"] for r in result),max(r["depth"] for r in result)],4).tolist()
    return row,result

def package(dest,split,rows,base,views):
    arrays={k:np.asarray([r[k] for r in rows],dtype=t) for k,t in DEFS.items()}
    for k,n in (("rgb",3),("local",3),("uv",2)):
        arrays[k]=arrays[k].reshape(-1,n)
    path=dest/("extra_"+split+".npz")
    ids=arrays["raw"]
    b.check(((ids%5==4)==(split=="val")).all(),"split leak")
    b.check(len(set(zip(ids,arrays["lidar_index"])))==len(ids),"duplicate return after packing")
    mx=0.
    for i in np.unique(ids):
        a=ids==i
        j,=np.flatnonzero(base["raw"]==i)
        t=base["T_source_actor"][j]
        v=views[i,"front"]
        T=np.asarray(v["T_source_world_from_camera"])
        world=arrays["local"][a]@t[:3,:3].T+t[:3,3]
        p=(world-T[:3,3])@T[:3,:3]@np.asarray(v["K"]).T
        uv=p[:,:2]/p[:,2:]-.5
        mx=max(mx,float(abs(uv-arrays["uv"][a]).max()))
        b.check(mx<.001 and abs(p[:,2]-arrays["depth"][a]).max()<.0001,"float32 projection")
        px=set(map(tuple,np.floor(arrays["uv"][a]+.5).astype(int)))
        old=set(map(tuple,np.floor(base["uv"][slice(*base["offsets"][j:j+2])]+.5).astype(int)))
        b.check(not old&px and len(px)==a.sum(),"packed duplicate")
    sha=b.npz(path,arrays)
    return dict(points=len(ids),raw=np.unique(ids).tolist(),sha256=sha,max_pixel_error=mx,
                existing_pixel_overlap=0,duplicate_ids=0)

def main(stage):
    src=json.loads(b.verified(SOURCE/"metrics.json",PIN))
    b.verified(SOURCE/"build.py",src["code"])
    code=b.digest(Path(__file__).read_bytes())
    before={}
    for prev in list(STAGES)[:list(STAGES).index(stage)]:
        snap=json.loads((HERE/prev/"audit.json").read_bytes())
        b.check(snap["verified"] and snap["code"]==code and snap["stage"]==prev,"pilot")
        before.update({r["raw"]:r for r in snap["rows"]})
    who,views,boxes,_=b.scene()
    labels=json.loads(b.verified(b.A,b.A_PIN))
    aliases={k:{"bzFbWRrSGOgEaXxnuGV0tw":"a20","NTjq-OhZ_97OMJ4xwJAxXg":"a9",
                "FDoqPvKui7wiOzIdTqqYiw":"a3"}.get(v["id"],v["id"]) for k,v in labels.items()}
    dest=HERE if stage=="full" else HERE/stage
    dest.mkdir(exist_ok=True)
    report=dict(stage=stage,code=code,source_metrics=PIN,frames_considered=len(STAGES[stage]),
                selector="Same sweep, strict box, front only, nearest valid projected LiDAR hit, semantic 11, no positive vehicle instance. 255 means ignored, not positive evidence. Reject nearer measured static depth. Other box intersections only.",
                rows=[],packages={},training_updates=0)
    for split in ("train","val"):
        indices=[i for i in STAGES[stage] if (i%5==4)==(split=="val")]
        if not indices:continue
        base=read_base(src,split)
        rows=[]
        for i in indices:
            frame=src["frames"][i]
            b.check(frame["raw"]==i and frame["split"]==split,"manifest split")
            if not frame["views"]["front"].get("blocked_by_actor",0): continue
            row,pts=supplement(i,frame,base,who,views,boxes[i],aliases)
            if i in before:b.check(before[i]==row,"replay")
            report["rows"].append(row)
            rows.extend(pts)
        report["packages"][split]=package(dest,split,rows,base,views)
    report["rows"].sort(key=lambda r:r["raw"])
    if stage!="full":b.check(len(report["rows"])==len(STAGES[stage]),"incomplete pilot")
    report["verified"]=True
    b.dump(dest/"audit.json",report)
    print(stage,report["packages"],[(r["raw"],r["extra"],r["blockers"]) for r in report["rows"]])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=STAGES)
    main(p.parse_args().stage)
