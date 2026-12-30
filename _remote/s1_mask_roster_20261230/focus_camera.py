"""Specific counterchecks for raw-right track 673758 and engineering equipment.
Run with taskset -c 4 hyporender-cpu/bin/python -IB focus_camera.py [--write].
"""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_labels import *
from train_labels import _camera_boxes

M=W/HERE.name
ld=read(M/"laser/index.json")
views={(r["raw"],r["camera"]):r for r in read(cfg["front3_views"])}
NAMES="road sidewalk building wall fence pole traffic_light traffic_sign vegetation terrain sky person rider car truck bus train motorcycle bicycle".split()
RIGHT="6737586f-ea49-473d-bf2f-e423cd19cdc7"
NEAR="12f4bbe6-53ee-4941-b0d3-b644c4bdc486"
def beam(i,k):
    p=M/"laser"/f"{i:03}_{k}.npz"
    assert digest(p)==ld["files"][p.name]
    with np.load(p,allow_pickle=False) as z:
        return tuple(z["ev_"+x] for x in ("x","y","track","z","id"))


def hist(x):
    return {str(int(i)):int(n) for i,n in Counter(x).most_common()}


def names(x):
    return {NAMES[int(i)]:n for i,n in hist(x).items()}


def bounds(x,y):
    if not len(x):return None
    return [int(x.min()),int(y.min()),int(x.max()),int(y.max())]


def owned(mask,x,y,t,depth):
    hit=mask[y,x]
    return dict(n=count(hit),owners=hist(t[hit]),median_m=round(float(np.median(depth[hit])),3) if hit.any() else None)


def median(a):
    return round(float(np.median(a)),4) if len(a) else None


def run():
    assert ld["source"]==digest(HERE/"laser.py")
    assert all(shutil.disk_usage(path).free>=10**10 for path in (HERE,M))
    boxes=_camera_boxes()
    cmaps=calibration()
    xy=cmaps[2]
    tallies=defaultdict(Counter)
    details=[]
    times=defaultdict(list)
    depth=defaultdict(list)
    extents=[]
    cases=[]
    semrows=defaultdict(Counter)
    pos=Counter()
    alltimes=Counter()
    a2core=Counter()
    cross=Counter()
    for i in range(199):
        ax,ay,at,az,ap=beam(i,0)
        labels0=rectified=None
        for k,c in enumerate(CAM):
            x,y,t,z,pid=beam(i,k)
            inst,sem,valid,ev,side=read_masks(views[i,c])
            if not k:
                raw=front(i,FULL,hashlib.sha256())[0]
                rectified=cv2.remap(raw,*cmaps[0],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            take=t==24
            if take.any():
                u,v=x[take],y[take]
                vals=sem[v,u]
                for label in ("all",c,"shared" if old(i) else "added"):
                    semrows[label].update(names(vals))
                    alltimes[label]+=1
                pos.update(hist(ev[v,u]))
                if (i,k) in {(129,0),(180,0),(190,1),(84,2),(135,0),(95,2)}:
                    cases.append(dict(raw=i,camera=c,xyxy=bounds(u,v),returns=len(u),depth_m=median(z[take]),
                                      semantics=names(vals),proxy=hist(ev[v,u])))
            if k!=2:continue
            core=positive_core(side)
            a2=t==3
            a2core.update(hist(core[y[a2],x[a2]]))
            if a2.any():times["a2_visible"].append(i)
            lens=boxes[i,k]
            idx={tag:j for j,(tag,b) in enumerate(lens,1)}
            if RIGHT not in idx:continue
            times["camera_673758"].append(i)
            ones=np.full_like(sem,13)
            wide=independent(lens,k,ones,valid,xy)
            strict=independent(lens,k,sem,valid,xy)
            r=wide==idx[RIGHT]
            strong=strict==idx[RIGHT]
            q=wide==idx.get(NEAR,-1)
            if NEAR in idx:times["co_camera"].append(i)
            unit=dict(raw=i,rect_xyxy=bounds(*np.nonzero(r)[::-1]),camera_xyxy=[round(float(a),1) for a in lens[idx[RIGHT]-1][1]],
                      right_px=count(r),strong_px=count(strong),train=hist(side[strong]),core=hist(core[strong]))
            for code,mask in [("673758",r),("673758_sem",strong),("12f4bb",q)]:
                unit[code]=owned(mask,x,y,t,z)
                hit=mask[y,x]
                tallies[code].update(unit[code]["owners"])
                if hit.any():
                    times[code+"_supported"].append(i)
                    cumulative=np.bincount(t[hit],minlength=256)
                    if cumulative[3]>cumulative[8]:times[code+"_a2_majority"].append(i)
                    if cumulative[3]>0 and cumulative[8]==0:times[code+"_a2_exclusive"].append(i)
                    depth[code].extend(z[hit].tolist())
            unit["all_a2"]=dict(n=count(a2),train=hist(side[y[a2],x[a2]]),core=hist(core[y[a2],x[a2]]),
                                depth_m=median(z[a2]),xyxy=bounds(x[a2],y[a2]))
            full=strong[y,x]
            shared,s0,s1=np.intersect1d(ap,pid[full],return_indices=True,assume_unique=True)
            assert np.array_equal(at[s0],t[full][s1])
            if len(shared):
                times["same_returns_in_front"].append(i)
                cross.update(dict(shared=len(shared),source_a2=count(at[s0]==3),
                                  front_labeled_a2=count(rectified[ay[s0],ax[s0]]==3),
                                  right_labeled_a7=count(side[y[full][s1],x[full][s1]]==8)))
                unit["same_front_returns"]=dict(n=len(shared),owner=hist(at[s0]),
                    labels=hist(rectified[ay[s0],ax[s0]]),right=hist(side[y[full][s1],x[full][s1]]))
            if unit["core"].get("8",0)>=8:times["a7_core"].append(i)
            if strong.any():
                tallies["training_assigned"].update(unit["train"])
                tallies["identity_core"].update(unit["core"])
            if r.any() and q.any() and len(z[r[y,x]]) and len(z[q[y,x]]):
                extents.append(float(np.median(z[r[y,x]])-np.median(z[q[y,x]])))
            details.append(unit)
    assert sum(semrows["all"].values())==sum(pos.values())
    return dict(script=digest(__file__),sources=dict(camera=clock.SOURCES["065"][-1],training=digest(HERE/"train_labels.py"),
             laser_index=digest(M/"laser/index.json"),semantic_receipt=digest(W/"hugsim_alignment_20261206/data/hugsim/semantics_receipt.json")),
        method=["Independent visible one-return-per-track-per-pixel from the fixed target scan. No neighboring scan votes.",
          "Camera keys are lens-chart exclusive 2D annotation interiors, trimmed by 12% and removing other vehicle boxes plus one pixel. Map to undistorted 480x320. Unfiltered counts do not consult training labels or segmentation. Suffix _sem additionally requires 3x3 vehicle semantics.",
          "Numbers are 1-based owner IDs, so 3=a2, 8=a7, 24=a23. Background=0, ignored=255. Camera support counts include all positive areas; identity_core has native erosion and a global 8-pixel actor threshold.",
          "front_labeled_a2 uses nearest Brown pullback of the native training raster. Cross-camera pairing requires the identical physical return index in both cameras. Semantic class names use Cityscapes train IDs. Coordinates are inclusive, rectified low grid unless explicitly camera_xyxy."],
        a2=dict(camera=CAM[2],camera_track=RIGHT,near_camera_track=NEAR,
             times={k:[len(v),min(v),max(v)] for k,v in times.items() if v},counts=tallies,
             depths={k:median(v) for k,v in depth.items()},median_delta_m=median(extents),
             shared_returns=cross,all_a2_right_return_core=a2core,frames=details),
        a23=dict(visible_views=alltimes,semantic=semrows,eval_owner=pos,examples=cases))


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--write"])
    out=run()
    payload=json.dumps(out,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if "--write" in sys.argv:
        p=HERE/"focus_camera.json"
        if not p.exists():
            with p.open("xb") as f:f.write(payload)
        assert p.read_bytes()==payload
    print(len(payload),sha(payload),{k:v for k,v in out["a2"].items() if k!="frames"})
    print(out["a23"]["semantic"]["all"],out["a23"]["eval_owner"])
