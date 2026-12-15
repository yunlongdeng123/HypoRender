"""Read-only native owner checks. Run at progressive via stdin, emit JSON only."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

CHECKPOINT="1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAM=("front_left","front","front_right")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def pixels(file,expected):
    data=file.read_bytes()
    assert sha256(data).hexdigest()==expected
    with Image.open(BytesIO(data)) as im:
        assert im.size==(480,320) and im.format=="PNG"
        return np.asarray(im).astype(np.int16)


def spans(indices):
    groups=[]
    for i in indices:
        if groups and groups[-1][1]==i-1:
            groups[-1][1]=i
        else:
            groups.append([i,i])
    return groups


def native(cam):
    folder=Path("../single/r2/native/a7_delete")/cam
    path=folder/"complete.json"
    data=read(path)
    assert data["camera"]==cam and data["checkpoint"]==CHECKPOINT and data["case"]=="a7_delete"
    assert len(data["rows"])==199
    before=[]
    reveal={key:[] for key in ("a2","a13","background","other_actor")}
    clipped=[]
    onset=[]
    for i,r in enumerate(data["rows"]):
        here=folder/f"raw{i:03d}"
        assert (i==r["raw"] and r==read(here/"receipt.json") and r["gold_error"]==0
                and r["edit"]==dict(actor="a7",remove=True))
        a,b=[pixels(here/name,r["files"][name]) for name in ("base_owner.png","owner.png")]
        assert a.shape==b.shape==(320,480) and np.count_nonzero(b==8)==r["target"]["8"]["n"]==0
        mask=a==8
        # capture_one.show also required alpha > .15. Check every owner here.
        assert int(mask.sum())>=r["source"]["8"]["n"]
        if cam=="front" and i in (6,7,8):
            path_npz=here/"layers.npz"
            require_sha=r["files"]["layers.npz"]
            assert sha(path_npz)==require_sha
            with np.load(path_npz,allow_pickle=False) as layers:
                exposed=(b==14)&mask
                onset.append(dict(raw=i,a13_before=int((a==14).sum()),a13_after=int((b==14).sum()),
                    from_a7=int(exposed.sum()),alpha_gt_015=int((layers["alpha"][exposed]>.15).sum()),
                    layers_sha256=require_sha))
        before.append(int(mask.sum()))
        if mask[:,[0,-1]].any() or mask[[0,-1]].any():
            clipped.append(i)
        region=b[mask]
        for key,owner in (("a2",3),("a13",14),("background",0)):
            reveal[key].append(int((region==owner).sum()))
        reveal["other_actor"].append(before[-1]-sum(reveal[k][-1] for k in ("a2","a13","background")))
    def totals(a):
        return dict(pixels=sum(a),raws=spans(i for i,n in enumerate(a) if n),frames=sum(n>0 for n in a))
    return dict(native_sha256=sha(path),owner_files=398,frames=199,before=totals(before),remaining_a7=0,
                before_alpha_gt_015=sum(r["source"]["8"]["n"] for r in data["rows"]),a13_onset=onset,
                clipped=spans(clipped),revealed={key:totals(a) for key,a in reveal.items()})


def review(cam):
    root=Path("gpu_runs/delete_a3_full02")
    qwen=root/"outputs/delete_a3/qwen"/cam/"complete.json"
    q=read(qwen)
    assert q["checkpoint"]==CHECKPOINT and q["camera"]==cam and q["verified"] and len(q["rows"])==199
    probes=[]
    for i in [70,80,90]:
        f3=root/"native/delete_a3"/cam/f"raw{i:03d}"
        f7=Path("../single/r2/native/a7_delete")/cam/f"raw{i:03d}"
        r3,r7=[read(f/"receipt.json") for f in (f3,f7)]
        assert r3["base"]==r7["base"] and r3["raw"]==r7["raw"]==i
        def get(root,record,name):
            return pixels(root/name,record["files"][name])
        base=get(f7,r7,"base.png")
        before=get(f7,r7,"base_owner.png")
        del7=get(f7,r7,"native.png")
        owner7=get(f7,r7,"owner.png")
        del3=get(f3,r3,"native.png")
        owner3=get(f3,r3,"owner.png")
        row=q["rows"][i]
        assert row["raw"]==i and row["target_a3_pixels"]==0
        result=pixels(Path(row["path"]),row["sha256"])
        # Counterfactual positive difference on unchanged background ownership.
        # A diagnostic for a7's shadow, not an instance shadow ground truth.
        footprint=(before==0)&(owner7==0)&(owner3==0)&((del7-base).mean(axis=2)>=8)
        altered=np.any(result!=del3,axis=2)
        body=owner3==8
        probes.append(dict(raw=i,a7_shadow_proxy_px=int(footprint.sum()),
                           proxy_changed=int((footprint&altered).sum()),
                           proxy_lightened_ge8=int((footprint&((result-del3).mean(axis=2)>=8)).sum()),
                           a7_px=int(body.sum()),a7_changed=int((body&altered).sum()),
                           **{k:row.get(k) for k in ("dark_native","dark_refined","added_bright_pixels",
                                                     "original_white_band","retained_white_band","peer_changed")}))
    return dict(qwen_sha256=sha(qwen),probes=probes)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(dict(checkpoint=CHECKPOINT,a7={c:native(c) for c in CAM},
                          a3={c:review(c) for c in CAM[1:]})))
